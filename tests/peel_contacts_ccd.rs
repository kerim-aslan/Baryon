// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

//! Full PEEL `TestScenes_ContactGeneration.cpp`, `TestScenes_CCD.cpp`, and `TestScenes_Kinematics.cpp` test suite.

use baryon::collision::{CompoundChild, StaticMeshData};
use baryon::math::{Pose, Quat, Vec3};
use baryon::{BodyDesc, BodyType, PhysicsWorld, Shape, SimulationSettings};
use std::sync::Arc;

fn world_default() -> PhysicsWorld {
	let mut w = PhysicsWorld::new();
	let mut s = SimulationSettings::default();
	s.thread_count = 4;
	w.set_settings(s);
	w.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
	w
}

fn add_ground(w: &mut PhysicsWorld, half_w: f32) {
	w.create_body(BodyDesc {
		pose: Pose::from_position(Vec3::new(0.0, -0.5, 0.0)),
		shape: Shape::Box {
			half_extents: Vec3::new(half_w, 0.5, half_w),
		},
		body_type: BodyType::Static,
		friction: 0.6,
		..Default::default()
	})
	.unwrap();
}

#[test]
fn peel_contact_dynamic_box_vs_large_static_sphere() {
	let mut w = world_default();
	w.create_body(BodyDesc {
		pose: Pose::from_position(Vec3::new(0.0, -50.0, 0.0)),
		shape: Shape::Sphere { radius: 50.0 },
		body_type: BodyType::Static,
		friction: 0.6,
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
	for _ in 0..120 {
		w.step(1.0 / 60.0);
	}
	let y = w.body(b).unwrap().pose.position.y;
	assert!(
		(y - 0.5).abs() < 0.12,
		"box on R=50m static sphere settled poorly: y={y}"
	);
}

#[test]
fn peel_contact_primitives_on_very_large_box() {
	let mut w = world_default();
	w.create_body(BodyDesc {
		pose: Pose::from_position(Vec3::new(0.0, -100.0, 0.0)),
		shape: Shape::Box {
			half_extents: Vec3::new(500.0, 100.0, 500.0),
		},
		body_type: BodyType::Static,
		friction: 0.5,
		..Default::default()
	})
	.unwrap();
	let sph = w
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(-3.0, 1.5, 0.0)),
			shape: Shape::Sphere { radius: 0.5 },
			mass: 1.0,
			..Default::default()
		})
		.unwrap();
	let bx = w
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 1.5, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.5),
			},
			mass: 1.0,
			..Default::default()
		})
		.unwrap();
	let cap = w
		.create_body(BodyDesc {
			pose: Pose::new(
				Vec3::new(3.0, 1.5, 0.0),
				Quat::from_rotation_z(std::f32::consts::FRAC_PI_2),
			),
			shape: Shape::Capsule {
				radius: 0.08,
				height: 1.8,
			},
			mass: 1.0,
			..Default::default()
		})
		.unwrap();
	for _ in 0..120 {
		w.step(1.0 / 60.0);
	}
	assert!((w.body(sph).unwrap().pose.position.y - 0.5).abs() < 0.08);
	assert!((w.body(bx).unwrap().pose.position.y - 0.5).abs() < 0.08);
	assert!((w.body(cap).unwrap().pose.position.y - 0.08).abs() < 0.08);
}

#[test]
fn peel_contact_very_large_triangle_and_sphere_mesh_unit() {
	let mut w = world_default();
	let verts = vec![
		Vec3::new(-200.0, 0.0, -200.0),
		Vec3::new(200.0, 0.0, -200.0),
		Vec3::new(0.0, 0.0, 200.0),
	];
	let mesh = Arc::new(StaticMeshData::new(&verts, &[0, 2, 1]).unwrap());
	w.create_body(BodyDesc {
		pose: Pose::IDENTITY,
		shape: Shape::StaticMesh(mesh),
		body_type: BodyType::Static,
		friction: 0.5,
		..Default::default()
	})
	.unwrap();
	let s = w
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 2.0, 0.0)),
			shape: Shape::Sphere { radius: 0.5 },
			mass: 1.0,
			..Default::default()
		})
		.unwrap();
	for _ in 0..120 {
		w.step(1.0 / 60.0);
	}
	let y = w.body(s).unwrap().pose.position.y;
	assert!((y - 0.5).abs() < 0.08, "sphere fell through very large triangle: y={y}");
}

#[test]
fn peel_contact_pcm_stress() {
	let mut w = world_default();
	add_ground(&mut w, 25.0);
	for i in 0..40 {
		w.create_body(BodyDesc {
			pose: Pose::new(
				Vec3::new(((i % 5) as f32 - 2.0) * 1.1, 0.6 + (i / 5) as f32 * 1.05, 0.0),
				Quat::from_rotation_y((i as f32) * 0.15),
			),
			shape: Shape::Box {
				half_extents: Vec3::new(0.5, 0.45, 0.5),
			},
			mass: 1.0,
			friction: 0.5,
			..Default::default()
		})
		.unwrap();
	}
	for _ in 0..150 {
		w.step(1.0 / 60.0);
	}
	for v in w.iter_bodies() {
		assert!(v.pose.is_finite() && v.pose.position.y > -1.0);
	}
}

#[test]
fn peel_ccd_dynamics_vs_statics_thin_walls() {
	let mut w = world_default();
	w.set_acceleration_field(Vec3::ZERO);
	// 4cm thin static wall at x=5
	w.create_body(BodyDesc {
		pose: Pose::from_position(Vec3::new(5.0, 0.0, 0.0)),
		shape: Shape::Box {
			half_extents: Vec3::new(0.02, 5.0, 5.0),
		},
		body_type: BodyType::Static,
		..Default::default()
	})
	.unwrap();
	let shapes = [
		Shape::Sphere { radius: 0.2 },
		Shape::Box {
			half_extents: Vec3::splat(0.2),
		},
		Shape::Capsule {
			radius: 0.15,
			height: 0.4,
		},
	];
	let mut bullets = Vec::new();
	for (i, sh) in shapes.into_iter().enumerate() {
		bullets.push(
			w.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(-5.0, (i as f32 - 1.0) * 1.5, 0.0)),
				shape: sh,
				mass: 1.0,
				use_ccd: true,
				linear_velocity: Vec3::new(400.0, 0.0, 0.0),
				..Default::default()
			})
			.unwrap(),
		);
	}
	for _ in 0..20 {
		w.step(1.0 / 60.0);
	}
	for (i, &h) in bullets.iter().enumerate() {
		let x = w.body(h).unwrap().pose.position.x;
		assert!(x < 5.0, "CCD bullet #{i} tunneled through 4cm wall: x={x}");
	}
}

#[test]
fn peel_ccd_dynamic_vs_stack_and_angular_ccd() {
	let mut w = world_default();
	add_ground(&mut w, 30.0);
	// Stack of boxes at x=3
	for i in 0..5 {
		w.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(3.0, 0.5 + i as f32 * 1.02, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.5),
			},
			mass: 1.0,
			..Default::default()
		})
		.unwrap();
	}
	// Fast spinning projectile (AngularCCD + Dynamic-Dynamic)
	let proj = w
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(-6.0, 2.0, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::new(0.8, 0.15, 0.15),
			},
			mass: 5.0,
			use_ccd: true,
			linear_velocity: Vec3::new(120.0, 0.0, 0.0),
			angular_velocity: Vec3::new(0.0, 0.0, 35.0),
			..Default::default()
		})
		.unwrap();
	for _ in 0..20 {
		w.step(1.0 / 60.0);
	}
	assert!(w.body(proj).unwrap().pose.is_finite());
	for v in w.iter_bodies() {
		assert!(v.pose.is_finite() && v.pose.position.y > -2.0);
	}
}

#[test]
fn peel_ccd_pile_of_thin_boxes_and_compound_cascade() {
	let mut w = world_default();
	add_ground(&mut w, 25.0);
	for i in 0..10 {
		w.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(-2.0, 0.1 + i as f32 * 0.25, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::new(0.8, 0.04, 0.8),
			},
			mass: 1.0,
			use_ccd: true,
			..Default::default()
		})
		.unwrap();
	}
	let comp = Shape::Compound(Arc::from([
		CompoundChild {
			local_pose: Pose::from_position(Vec3::new(-0.3, 0.0, 0.0)),
			shape: Shape::Sphere { radius: 0.25 },
		},
		CompoundChild {
			local_pose: Pose::from_position(Vec3::new(0.3, 0.0, 0.0)),
			shape: Shape::Sphere { radius: 0.25 },
		},
	]));
	for i in 0..8 {
		w.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(2.0, 2.0 + i as f32 * 1.2, 0.0)),
			shape: comp.clone(),
			mass: 1.0,
			use_ccd: true,
			..Default::default()
		})
		.unwrap();
	}
	for _ in 0..120 {
		w.step(1.0 / 60.0);
	}
	for v in w.iter_bodies() {
		assert!(v.pose.is_finite() && v.pose.position.y > -1.0);
	}
}

#[test]
fn peel_kinematics_moving_elevator_platform() {
	let mut w = world_default();
	let elev = w
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 0.0, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::new(3.0, 0.25, 3.0),
			},
			body_type: BodyType::Kinematic,
			friction: 0.8,
			..Default::default()
		})
		.unwrap();
	let cargo = w
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 0.76, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.5),
			},
			mass: 2.0,
			friction: 0.8,
			..Default::default()
		})
		.unwrap();
	for s in 1..=90 {
		let y = (s as f32) * 0.05;
		w.body_mut(elev)
			.unwrap()
			.move_kinematic_to(&Pose::from_position(Vec3::new(0.0, y, 0.0)), 1.0 / 60.0)
			.unwrap();
		w.step(1.0 / 60.0);
	}
	let cy = w.body(cargo).unwrap().pose.position.y;
	assert!(cy > 4.5, "cargo should ride kinematic elevator upward, y={cy}");
}
