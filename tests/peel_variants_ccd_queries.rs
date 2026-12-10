// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

//! 30 PEEL `TestScenes_CCD.cpp`, `TestScenes_ContactGeneration.cpp`, `TestScenes_Raycast.cpp`,
//! `TestScenes_Overlap.cpp`, and `TestScenes_Sweep.cpp` variant tests.

use baryon::collision::{CompoundChild, StaticMeshData};
use baryon::math::{Pose, Quat, Vec3};
use baryon::{BodyDesc, BodyType, PhysicsWorld, Shape, SimulationSettings};
use std::sync::Arc;

fn new_world() -> PhysicsWorld {
	let mut w = PhysicsWorld::new();
	let mut s = SimulationSettings::default();
	s.thread_count = 4;
	w.set_settings(s);
	w.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
	w
}

fn build_flat_mesh(g: usize, step: f32) -> Arc<StaticMeshData> {
	let mut verts = Vec::with_capacity((g + 1) * (g + 1));
	for iz in 0..=g {
		for ix in 0..=g {
			verts.push(Vec3::new(
				(ix as f32 - g as f32 * 0.5) * step,
				0.0,
				(iz as f32 - g as f32 * 0.5) * step,
			));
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

fn ccd_wall_test(wall_thickness: f32, speed: f32, wall_yaw: f32, shape: Shape) {
	let mut w = new_world();
	w.set_acceleration_field(Vec3::ZERO);
	w.create_body(BodyDesc {
		pose: Pose::new(Vec3::new(5.0, 0.0, 0.0), Quat::from_rotation_y(wall_yaw)),
		shape: Shape::Box {
			half_extents: Vec3::new(wall_thickness * 0.5, 50.0, 200.0),
		},
		body_type: BodyType::Static,
		..Default::default()
	})
	.unwrap();
	let b = w
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(-5.0, 0.0, 0.0)),
			shape,
			mass: 1.0,
			use_ccd: true,
			linear_velocity: Vec3::new(speed, 0.0, 0.0),
			..Default::default()
		})
		.unwrap();
	for _ in 0..20 {
		w.step(1.0 / 60.0);
	}
	let pos = w.body(b).unwrap().pose.position;
	let front_normal = Quat::from_rotation_y(wall_yaw) * Vec3::NEG_X;
	let signed_front_dist = (pos - Vec3::new(5.0, 0.0, 0.0)).dot(front_normal);
	assert!(
		signed_front_dist > -wall_thickness * 2.0,
		"CCD tunneled through rotated wall (thick={wall_thickness}, v={speed}, yaw={wall_yaw}): pos={pos:?}, signed_front_dist={signed_front_dist}"
	);
}

// --- CCD 01..06 + BehaviorAfterImpact + CompoundCascade + ConvexCascade + PileOfThinBoxes2 (10) ---
#[test]
fn peel_ccd_dynamics_vs_statics_01() {
	ccd_wall_test(0.05, 200.0, 0.0, Shape::Sphere { radius: 0.25 });
}
#[test]
fn peel_ccd_dynamics_vs_statics_02() {
	ccd_wall_test(
		0.04,
		350.0,
		0.0,
		Shape::Box {
			half_extents: Vec3::splat(0.2),
		},
	);
}
#[test]
fn peel_ccd_dynamics_vs_statics_03() {
	ccd_wall_test(0.03, 500.0, 0.4, Shape::Sphere { radius: 0.2 });
}
#[test]
fn peel_ccd_dynamics_vs_statics_04() {
	ccd_wall_test(
		0.04,
		500.0,
		-0.5,
		Shape::Box {
			half_extents: Vec3::splat(0.25),
		},
	);
}
#[test]
fn peel_ccd_dynamics_vs_statics_05() {
	ccd_wall_test(
		0.04,
		400.0,
		0.2,
		Shape::Capsule {
			radius: 0.18,
			height: 0.4,
		},
	);
}
#[test]
fn peel_ccd_dynamics_vs_statics_06() {
	ccd_wall_test(0.02, 850.0, 0.0, Shape::Sphere { radius: 0.2 });
}

#[test]
fn peel_ccd_behavior_after_impact() {
	let mut w = new_world();
	w.create_body(BodyDesc {
		pose: Pose::from_position(Vec3::new(5.0, 2.0, 0.0)),
		shape: Shape::Box {
			half_extents: Vec3::new(0.05, 4.0, 4.0),
		},
		body_type: BodyType::Static,
		restitution: 0.8,
		..Default::default()
	})
	.unwrap();
	let b = w
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(-5.0, 2.0, 0.0)),
			shape: Shape::Sphere { radius: 0.3 },
			mass: 1.0,
			restitution: 0.8,
			use_ccd: true,
			linear_velocity: Vec3::new(150.0, 0.0, 0.0),
			..Default::default()
		})
		.unwrap();
	for _ in 0..30 {
		w.step(1.0 / 60.0);
	}
	assert!(
		w.body(b).unwrap().motion.linear_velocity.x < 0.0,
		"CCD ball should rebound back"
	);
}

#[test]
fn peel_ccd_dynamic_dynamic_compound_cascade() {
	let mut w = new_world();
	w.create_body(BodyDesc {
		pose: Pose::from_position(Vec3::new(0.0, -0.5, 0.0)),
		shape: Shape::Box {
			half_extents: Vec3::new(25.0, 0.5, 25.0),
		},
		body_type: BodyType::Static,
		..Default::default()
	})
	.unwrap();
	let comp = Shape::Compound(Arc::from([
		CompoundChild {
			local_pose: Pose::from_position(Vec3::new(-0.3, 0.0, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.2),
			},
		},
		CompoundChild {
			local_pose: Pose::from_position(Vec3::new(0.3, 0.0, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.2),
			},
		},
	]));
	for i in 0..10 {
		w.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 1.0 + i as f32 * 0.8, 0.0)),
			shape: comp.clone(),
			mass: 1.0,
			use_ccd: true,
			..Default::default()
		})
		.unwrap();
	}
	for _ in 0..90 {
		w.step(1.0 / 60.0);
	}
	for v in w.iter_bodies() {
		assert!(v.pose.is_finite() && v.pose.position.y > -1.0);
	}
}

#[test]
fn peel_ccd_dynamic_dynamic_convex_cascade() {
	let mut w = new_world();
	w.create_body(BodyDesc {
		pose: Pose::from_position(Vec3::new(0.0, -0.5, 0.0)),
		shape: Shape::Box {
			half_extents: Vec3::new(25.0, 0.5, 25.0),
		},
		body_type: BodyType::Static,
		..Default::default()
	})
	.unwrap();
	let hull = Shape::ConvexHull {
		vertices: Arc::from([
			Vec3::X * 0.4,
			Vec3::NEG_X * 0.4,
			Vec3::Y * 0.4,
			Vec3::NEG_Y * 0.4,
			Vec3::Z * 0.4,
			Vec3::NEG_Z * 0.4,
		]),
	};
	for i in 0..12 {
		w.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 1.0 + i as f32 * 0.9, 0.0)),
			shape: hull.clone(),
			mass: 1.0,
			use_ccd: true,
			..Default::default()
		})
		.unwrap();
	}
	for _ in 0..90 {
		w.step(1.0 / 60.0);
	}
	for v in w.iter_bodies() {
		assert!(v.pose.is_finite() && v.pose.position.y > -1.0);
	}
}

#[test]
fn peel_ccd_pile_of_thin_boxes_2() {
	let mut w = new_world();
	w.create_body(BodyDesc {
		pose: Pose::from_position(Vec3::new(0.0, -0.5, 0.0)),
		shape: Shape::Box {
			half_extents: Vec3::new(25.0, 0.5, 25.0),
		},
		body_type: BodyType::Static,
		..Default::default()
	})
	.unwrap();
	for i in 0..16 {
		w.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 0.1 + i as f32 * 0.18, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::new(1.2, 0.03, 1.2),
			},
			mass: 1.0,
			use_ccd: true,
			..Default::default()
		})
		.unwrap();
	}
	for _ in 0..90 {
		w.step(1.0 / 60.0);
	}
	for v in w.iter_bodies() {
		assert!(v.pose.is_finite());
		if v.body_type() == BodyType::Dynamic {
			assert!(
				v.pose.position.y > -0.1,
				"thin box fell through floor: y={}",
				v.pose.position.y
			);
		}
	}
}

// --- ContactGeneration unit tests: FC/VC/EC + LargeBox variants (8) ---
#[test]
fn peel_contact_sphere_mesh_unit_fc() {
	let mut w = new_world();
	let mesh = build_flat_mesh(4, 4.0);
	w.create_body(BodyDesc {
		pose: Pose::IDENTITY,
		shape: Shape::StaticMesh(mesh),
		body_type: BodyType::Static,
		..Default::default()
	})
	.unwrap();
	// Face Center (FC) drop
	let s = w
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(1.0, 1.5, 1.0)),
			shape: Shape::Sphere { radius: 0.5 },
			mass: 1.0,
			..Default::default()
		})
		.unwrap();
	for _ in 0..90 {
		w.step(1.0 / 60.0);
	}
	assert!((w.body(s).unwrap().pose.position.y - 0.5).abs() < 0.06);
}

#[test]
fn peel_contact_sphere_mesh_unit_vc() {
	let mut w = new_world();
	let mesh = build_flat_mesh(4, 4.0);
	w.create_body(BodyDesc {
		pose: Pose::IDENTITY,
		shape: Shape::StaticMesh(mesh),
		body_type: BodyType::Static,
		..Default::default()
	})
	.unwrap();
	// Vertex Contact (VC) drop directly onto (0,0,0) shared vertex
	let s = w
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 1.5, 0.0)),
			shape: Shape::Sphere { radius: 0.5 },
			mass: 1.0,
			..Default::default()
		})
		.unwrap();
	for _ in 0..90 {
		w.step(1.0 / 60.0);
	}
	assert!((w.body(s).unwrap().pose.position.y - 0.5).abs() < 0.06);
}

#[test]
fn peel_contact_sphere_mesh_unit_ec() {
	let mut w = new_world();
	let mesh = build_flat_mesh(4, 4.0);
	w.create_body(BodyDesc {
		pose: Pose::IDENTITY,
		shape: Shape::StaticMesh(mesh),
		body_type: BodyType::Static,
		..Default::default()
	})
	.unwrap();
	// Edge Contact (EC) drop directly onto shared edge
	let s = w
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(2.0, 1.5, 0.0)),
			shape: Shape::Sphere { radius: 0.5 },
			mass: 1.0,
			..Default::default()
		})
		.unwrap();
	for _ in 0..90 {
		w.step(1.0 / 60.0);
	}
	assert!((w.body(s).unwrap().pose.position.y - 0.5).abs() < 0.06);
}

#[test]
fn peel_contact_box_on_large_box() {
	let mut w = new_world();
	w.create_body(BodyDesc {
		pose: Pose::from_position(Vec3::new(0.0, -50.0, 0.0)),
		shape: Shape::Box {
			half_extents: Vec3::new(500.0, 50.0, 500.0),
		},
		body_type: BodyType::Static,
		..Default::default()
	})
	.unwrap();
	let b = w
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 1.5, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.5),
			},
			mass: 1.0,
			..Default::default()
		})
		.unwrap();
	for _ in 0..90 {
		w.step(1.0 / 60.0);
	}
	assert!((w.body(b).unwrap().pose.position.y - 0.5).abs() < 0.06);
}

#[test]
fn peel_contact_capsule_on_large_box() {
	let mut w = new_world();
	w.create_body(BodyDesc {
		pose: Pose::from_position(Vec3::new(0.0, -50.0, 0.0)),
		shape: Shape::Box {
			half_extents: Vec3::new(500.0, 50.0, 500.0),
		},
		body_type: BodyType::Static,
		..Default::default()
	})
	.unwrap();
	let c = w
		.create_body(BodyDesc {
			pose: Pose::new(
				Vec3::new(0.0, 1.5, 0.0),
				Quat::from_rotation_z(std::f32::consts::FRAC_PI_2),
			),
			shape: Shape::Capsule {
				radius: 0.35,
				height: 1.0,
			},
			mass: 1.0,
			..Default::default()
		})
		.unwrap();
	for _ in 0..90 {
		w.step(1.0 / 60.0);
	}
	assert!((w.body(c).unwrap().pose.position.y - 0.35).abs() < 0.06);
}

#[test]
fn peel_contact_thin_capsule_on_boxes() {
	let mut w = new_world();
	for ix in -1..=1 {
		w.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(ix as f32 * 1.5, -0.5, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::new(0.5, 0.5, 2.0),
			},
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();
	}
	let c = w
		.create_body(BodyDesc {
			pose: Pose::new(
				Vec3::new(0.0, 1.2, 0.0),
				Quat::from_rotation_z(std::f32::consts::FRAC_PI_2),
			),
			shape: Shape::Capsule {
				radius: 0.06,
				height: 3.5,
			},
			mass: 1.0,
			..Default::default()
		})
		.unwrap();
	for _ in 0..90 {
		w.step(1.0 / 60.0);
	}
	assert!(w.body(c).unwrap().pose.position.y > -0.2);
}

#[test]
fn peel_contact_dynamic_convex_vs_large_static_sphere() {
	let mut w = new_world();
	w.create_body(BodyDesc {
		pose: Pose::from_position(Vec3::new(0.0, -50.0, 0.0)),
		shape: Shape::Sphere { radius: 50.0 },
		body_type: BodyType::Static,
		..Default::default()
	})
	.unwrap();
	let hull = Shape::ConvexHull {
		vertices: Arc::from([
			Vec3::X * 0.5,
			Vec3::NEG_X * 0.5,
			Vec3::Y * 0.5,
			Vec3::NEG_Y * 0.5,
			Vec3::Z * 0.5,
			Vec3::NEG_Z * 0.5,
		]),
	};
	let b = w
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 1.5, 0.0)),
			shape: hull,
			mass: 1.0,
			..Default::default()
		})
		.unwrap();
	for _ in 0..90 {
		w.step(1.0 / 60.0);
	}
	assert!(w.body(b).unwrap().pose.position.y > 0.1);
}

#[test]
fn peel_contact_sphere_mesh_unit_rolling() {
	let mut w = new_world();
	let mesh = build_flat_mesh(16, 1.5);
	w.create_body(BodyDesc {
		pose: Pose::IDENTITY,
		shape: Shape::StaticMesh(mesh),
		body_type: BodyType::Static,
		friction: 0.05,
		..Default::default()
	})
	.unwrap();
	let s = w
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(-8.0, 0.5, 0.0)),
			shape: Shape::Sphere { radius: 0.5 },
			mass: 1.0,
			friction: 0.05,
			linear_velocity: Vec3::new(10.0, 0.0, 0.0),
			..Default::default()
		})
		.unwrap();
	let mut max_vy = 0.0_f32;
	for _ in 0..60 {
		w.step(1.0 / 60.0);
		max_vy = max_vy.max(w.body(s).unwrap().motion.linear_velocity.y.abs());
	}
	assert!(max_vy < 0.25, "sphere bounced on flat mesh seam: max_vy={max_vy}");
}

// --- Raycast (4) + OverlapAny vs OverlapObjects (4) + Sweep variants (4) ---
fn setup_query_arena() -> PhysicsWorld {
	let mut w = new_world();
	let mesh = build_flat_mesh(10, 3.0);
	w.create_body(BodyDesc {
		pose: Pose::IDENTITY,
		shape: Shape::StaticMesh(mesh),
		body_type: BodyType::Static,
		..Default::default()
	})
	.unwrap();
	for i in 0..36 {
		let x = ((i % 6) as f32 - 2.5) * 3.0;
		let z = ((i / 6) as f32 - 2.5) * 3.0;
		w.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(x, 1.5, z)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.6),
			},
			mass: 1.0,
			..Default::default()
		})
		.unwrap();
	}
	w.step(1.0 / 60.0);
	w
}

#[test]
fn peel_raycast_static_1() {
	let w = setup_query_arena();
	let mut hits = 0;
	for i in 0..500 {
		let x = ((i % 20) as f32 - 9.5) * 1.0;
		let z = ((i / 20) as f32 - 12.0) * 1.0;
		if w.raycast(Vec3::new(x, 10.0, z), Vec3::NEG_Y, 20.0, u32::MAX).is_some() {
			hits += 1;
		}
	}
	assert_eq!(hits, 500);
}

#[test]
fn peel_raycast_static_2() {
	let w = setup_query_arena();
	let all = w.raycast_all(Vec3::new(-12.0, 1.5, 1.5), Vec3::X, 25.0, u32::MAX);
	assert!(!all.is_empty());
}

#[test]
fn peel_raycast_dynamic_1() {
	let mut w = setup_query_arena();
	for _ in 0..20 {
		w.step(1.0 / 60.0);
	}
	assert!(
		w.raycast(Vec3::new(-1.5, 10.0, -1.5), Vec3::NEG_Y, 20.0, u32::MAX)
			.is_some()
	);
}

#[test]
fn peel_raycast_dynamic_2() {
	let mut w = setup_query_arena();
	for _ in 0..20 {
		w.step(1.0 / 60.0);
	}
	let mut hits = 0;
	for i in 0..200 {
		let a = (i as f32 / 200.0) * std::f32::consts::TAU;
		if w.raycast(
			Vec3::new(a.cos() * 12.0, 1.0, a.sin() * 12.0),
			Vec3::new(-a.cos(), 0.0, -a.sin()),
			25.0,
			u32::MAX,
		)
		.is_some()
		{
			hits += 1;
		}
	}
	assert!(hits > 100);
}

#[test]
fn peel_overlap_any_vs_objects_spheres() {
	let w = setup_query_arena();
	let res = w.overlap_sphere(Vec3::new(0.0, 1.5, 0.0), 4.0, u32::MAX);
	assert!(!res.is_empty());
	assert!(res.len() >= 4);
}

#[test]
fn peel_overlap_any_vs_objects_boxes() {
	let w = setup_query_arena();
	let res = w.overlap_box(Vec3::new(0.0, 1.5, 0.0), Vec3::splat(4.0), Quat::IDENTITY, u32::MAX);
	assert!(res.len() >= 4);
}

#[test]
fn peel_overlap_any_vs_objects_capsules() {
	let w = setup_query_arena();
	let cap = Shape::Capsule {
		radius: 2.5,
		height: 4.0,
	};
	let res = w.overlap_shape(&cap, &Pose::from_position(Vec3::new(0.0, 1.5, 0.0)), u32::MAX);
	assert!(res.len() >= 4);
}

#[test]
fn peel_overlap_giant_sphere_and_box() {
	let w = setup_query_arena();
	assert!(w.overlap_sphere(Vec3::ZERO, 20.0, u32::MAX).len() >= 30);
	assert!(
		w.overlap_box(Vec3::ZERO, Vec3::splat(20.0), Quat::IDENTITY, u32::MAX)
			.len()
			>= 30
	);
}

#[test]
fn peel_sweep_accuracy_1_and_2() {
	let w = setup_query_arena();
	let hit = w
		.sweep_sphere(Vec3::new(0.0, 10.0, 0.0), 0.4, Vec3::NEG_Y, 20.0, u32::MAX)
		.unwrap();
	assert!(hit.distance > 7.0 && hit.distance < 10.5);
	let hit2 = w
		.sweep_box(
			Vec3::new(1.5, 10.0, 1.5),
			Vec3::splat(0.3),
			Quat::from_rotation_y(0.5),
			Vec3::NEG_Y,
			20.0,
			u32::MAX,
		)
		.unwrap();
	assert!(hit2.distance > 6.5 && hit2.distance < 10.5);
}

#[test]
fn peel_sweep_box_variants() {
	let w = setup_query_arena();
	assert!(
		w.sweep_box(
			Vec3::new(-12.0, 1.5, 1.5),
			Vec3::splat(0.4),
			Quat::IDENTITY,
			Vec3::X,
			25.0,
			u32::MAX
		)
		.is_some()
	);
	assert!(
		w.sweep_all(
			&Shape::Box {
				half_extents: Vec3::splat(0.4)
			},
			&Pose::from_position(Vec3::new(-12.0, 1.5, 1.5)),
			Vec3::X,
			25.0,
			u32::MAX
		)
		.len()
			>= 2
	);
}

#[test]
fn peel_sweep_sphere_and_capsule_variants() {
	let w = setup_query_arena();
	assert!(
		w.sweep_sphere(Vec3::new(-12.0, 1.5, 1.5), 0.4, Vec3::X, 25.0, u32::MAX)
			.is_some()
	);
	let cap = Shape::Capsule {
		radius: 0.3,
		height: 0.6,
	};
	assert!(
		w.sweep_shape(
			&cap,
			&Pose::from_position(Vec3::new(-12.0, 1.5, 1.5)),
			Vec3::X,
			25.0,
			u32::MAX
		)
		.is_some()
	);
}

#[test]
fn peel_sweep_convex_vs_mesh() {
	let w = setup_query_arena();
	let hull = Shape::ConvexHull {
		vertices: Arc::from([
			Vec3::X * 0.4,
			Vec3::NEG_X * 0.4,
			Vec3::Y * 0.4,
			Vec3::NEG_Y * 0.4,
			Vec3::Z * 0.4,
			Vec3::NEG_Z * 0.4,
		]),
	};
	assert!(
		w.sweep_shape(
			&hull,
			&Pose::from_position(Vec3::new(0.0, 10.0, 0.0)),
			Vec3::NEG_Y,
			20.0,
			u32::MAX
		)
		.is_some()
	);
}
