// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

//! Full PEEL `TestScenes_Behavior.cpp`, `TestScenes_Cylinders.cpp`, and `TestScenes_API.cpp` test suite.

use baryon::collision::{CompoundChild, StaticMeshData};
use baryon::math::{Pose, Quat, Vec3};
use baryon::{BodyDesc, BodyType, CollisionFilter, PhysicsWorld, Shape, SimulationSettings};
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
		restitution: 0.0,
		..Default::default()
	})
	.expect("ground");
}

fn step_and_check(w: &mut PhysicsWorld, steps: usize, min_y: f32, name: &str) {
	for _ in 0..steps {
		w.step(1.0 / 60.0);
	}
	for v in w.iter_bodies() {
		assert!(v.pose.is_finite(), "{name}: non-finite pose");
		assert!(v.motion.linear_velocity.is_finite(), "{name}: non-finite linvel");
		assert!(v.motion.angular_velocity.is_finite(), "{name}: non-finite angvel");
		assert!(
			v.pose.position.y >= min_y,
			"{name}: fell below {min_y} (y={})",
			v.pose.position.y
		);
	}
}

fn domino_row(friction: f32, count: usize) -> (PhysicsWorld, Vec<baryon::BodyHandle>) {
	let mut w = world_default();
	add_ground(&mut w, 40.0);
	let mut handles = Vec::with_capacity(count);
	for i in 0..count {
		let h = w
			.create_body(BodyDesc {
				pose: Pose::new(
					Vec3::new(i as f32 * 0.75, if i == 0 { 1.06 } else { 1.0 }, 0.0),
					if i == 0 {
						Quat::from_rotation_z(-0.22)
					} else {
						Quat::IDENTITY
					},
				),
				shape: Shape::Box {
					half_extents: Vec3::new(0.1, 1.0, 0.5),
				},
				mass: 1.0,
				friction,
				restitution: 0.1,
				angular_velocity: if i == 0 { Vec3::new(0.0, 0.0, -3.5) } else { Vec3::ZERO },
				..Default::default()
			})
			.unwrap();
		handles.push(h);
	}
	(w, handles)
}

#[test]
fn peel_dominos_high_friction() {
	let (mut w, hs) = domino_row(0.8, 20);
	step_and_check(&mut w, 300, -1.0, "DominosHighFriction");
	let last_y = w.body(*hs.last().unwrap()).unwrap().pose.position.y;
	assert!(
		last_y < 0.85,
		"last domino should topple under high friction, y={last_y}"
	);
}

#[test]
fn peel_dominos_low_friction() {
	let (mut w, hs) = domino_row(0.05, 25);
	step_and_check(&mut w, 180, -1.0, "DominosLowFriction");
	assert!(w.body(hs[0]).unwrap().pose.is_finite());
}

#[test]
fn peel_dominos_ex_curved_chain() {
	let mut w = world_default();
	add_ground(&mut w, 30.0);
	for i in 0..30 {
		let a = (i as f32) * 0.12;
		let r = 6.0;
		let pos = Vec3::new(a.cos() * r, 1.0, a.sin() * r);
		w.create_body(BodyDesc {
			pose: Pose::new(pos, Quat::from_rotation_y(-a)),
			shape: Shape::Box {
				half_extents: Vec3::new(0.45, 1.0, 0.1),
			},
			mass: 1.0,
			friction: 0.6,
			linear_velocity: if i == 0 { Vec3::new(0.0, 0.0, 4.5) } else { Vec3::ZERO },
			..Default::default()
		})
		.unwrap();
	}
	step_and_check(&mut w, 180, -1.0, "DominosEx");
}

#[test]
fn peel_capsule_stack_and_stack2() {
	let mut w = world_default();
	add_ground(&mut w, 20.0);
	for i in 0..5 {
		w.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(-2.0, 0.75 + i as f32 * 1.51, 0.0)),
			shape: Shape::Capsule {
				radius: 0.35,
				height: 0.8,
			},
			mass: 1.0,
			friction: 0.6,
			..Default::default()
		})
		.unwrap();
		// Horizontal capsule stack (CapsuleStack2)
		w.create_body(BodyDesc {
			pose: Pose::new(
				Vec3::new(2.0, 0.35 + i as f32 * 0.705, 0.0),
				Quat::from_rotation_z(std::f32::consts::FRAC_PI_2),
			),
			shape: Shape::Capsule {
				radius: 0.35,
				height: 1.2,
			},
			mass: 1.0,
			friction: 0.7,
			..Default::default()
		})
		.unwrap();
	}
	step_and_check(&mut w, 180, -1.0, "CapsuleStack1&2");
}

#[test]
fn peel_box_tower_15() {
	let mut w = world_default();
	add_ground(&mut w, 20.0);
	let mut top = None;
	for i in 0..15 {
		top = Some(
			w.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(0.0, 0.5 + i as f32 * 1.001, 0.0)),
				shape: Shape::Box {
					half_extents: Vec3::splat(0.5),
				},
				mass: 1.0,
				friction: 0.6,
				..Default::default()
			})
			.unwrap(),
		);
	}
	step_and_check(&mut w, 240, -1.0, "BoxTower");
	let ty = w.body(top.unwrap()).unwrap().pose.position.y;
	assert!(ty > 14.0, "15-box tower sagged excessively: top_y={ty}");
}

#[test]
fn peel_stacked_spheres() {
	let mut w = world_default();
	add_ground(&mut w, 20.0);
	for i in 0..4 {
		w.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 0.5 + i as f32 * 1.002, 0.0)),
			shape: Shape::Sphere { radius: 0.5 },
			mass: 1.0,
			friction: 0.5,
			..Default::default()
		})
		.unwrap();
	}
	step_and_check(&mut w, 120, -1.0, "StackedSpheres");
}

#[test]
fn peel_initial_velocities() {
	let mut w = world_default();
	w.set_acceleration_field(Vec3::ZERO);
	let b = w
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::ZERO),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.5),
			},
			mass: 1.0,
			linear_damping: 0.0,
			angular_damping: 0.0,
			linear_velocity: Vec3::new(10.0, 0.0, 0.0),
			angular_velocity: Vec3::new(0.0, 3.0, 0.0),
			..Default::default()
		})
		.unwrap();
	step_and_check(&mut w, 60, -10.0, "InitialVelocities");
	let pos = w.body(b).unwrap().pose.position;
	assert!((pos.x - 10.0).abs() < 0.05, "expected x~10.0 after 1s, got {}", pos.x);
}

#[test]
fn peel_gyroscopic_precession() {
	let mut w = world_default();
	let mut s = *w.settings();
	s.set_gyroscopic_torque(true);
	w.set_settings(s);
	w.set_acceleration_field(Vec3::ZERO);
	let b = w
		.create_body(BodyDesc {
			pose: Pose::IDENTITY,
			shape: Shape::Box {
				half_extents: Vec3::new(0.15, 0.5, 1.2),
			},
			mass: 2.0,
			linear_damping: 0.0,
			angular_damping: 0.0,
			angular_velocity: Vec3::new(0.1, 12.0, 0.0),
			..Default::default()
		})
		.unwrap();
	step_and_check(&mut w, 180, -10.0, "GyroscopicPrecession");
	assert!(w.body(b).unwrap().motion.angular_velocity.length() > 1.0);
}

#[test]
fn peel_high_mass_ratio_collisions() {
	let mut w = world_default();
	add_ground(&mut w, 25.0);
	let light = w
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 0.5, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.5),
			},
			mass: 1.0,
			..Default::default()
		})
		.unwrap();
	w.create_body(BodyDesc {
		pose: Pose::from_position(Vec3::new(-4.0, 1.0, 0.0)),
		shape: Shape::Box {
			half_extents: Vec3::splat(1.0),
		},
		mass: 500.0,
		linear_velocity: Vec3::new(8.0, 0.0, 0.0),
		..Default::default()
	})
	.unwrap();
	step_and_check(&mut w, 120, -1.0, "HighMassRatioCollisions");
	assert!(w.body(light).unwrap().pose.position.x > 2.0);
}

#[test]
fn peel_high_mass_ratio_1000_to_1() {
	let mut w = world_default();
	add_ground(&mut w, 20.0);
	let light = w
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 0.5, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.5),
			},
			mass: 1.0,
			friction: 0.6,
			..Default::default()
		})
		.unwrap();
	w.create_body(BodyDesc {
		pose: Pose::from_position(Vec3::new(0.0, 2.02, 0.0)),
		shape: Shape::Box {
			half_extents: Vec3::splat(1.0),
		},
		mass: 1000.0,
		friction: 0.6,
		..Default::default()
	})
	.unwrap();
	step_and_check(&mut w, 180, -1.0, "HighMassRatio1000");
	let ly = w.body(light).unwrap().pose.position.y;
	assert!((ly - 0.5).abs() < 0.05, "1000:1 base box crushed: y={ly}");
}

#[test]
fn peel_friction_ramps_1_2_3() {
	let mut w = world_default();
	let angle = 22.0_f32.to_radians();
	w.create_body(BodyDesc {
		pose: Pose::new(Vec3::new(0.0, 3.0, 0.0), Quat::from_rotation_z(-angle)),
		shape: Shape::Box {
			half_extents: Vec3::new(10.0, 0.25, 8.0),
		},
		body_type: BodyType::Static,
		friction: 1.0,
		..Default::default()
	})
	.unwrap();
	let mut boxes = Vec::new();
	for (i, mu) in [0.05_f32, 0.2, 0.4, 0.6, 0.85].into_iter().enumerate() {
		boxes.push(
			w.create_body(BodyDesc {
				pose: Pose::new(
					Vec3::new(-5.0, 5.5, (i as f32 - 2.0) * 2.2),
					Quat::from_rotation_z(-angle),
				),
				shape: Shape::Box {
					half_extents: Vec3::splat(0.45),
				},
				mass: 1.0,
				friction: mu,
				..Default::default()
			})
			.unwrap(),
		);
	}
	step_and_check(&mut w, 120, -10.0, "FrictionRamps");
	let x_low = w.body(boxes[0]).unwrap().pose.position.x;
	let x_high = w.body(boxes[4]).unwrap().pose.position.x;
	assert!(
		x_low > x_high + 2.0,
		"friction ordering broken: low={x_low}, high={x_high}"
	);
}

#[test]
fn peel_restitution_columns() {
	let mut w = world_default();
	add_ground(&mut w, 20.0);
	let mut max_y = [0.0_f32; 4];
	let mut hs = Vec::new();
	for (i, e) in [0.0_f32, 0.4, 0.75, 1.0].into_iter().enumerate() {
		hs.push(
			w.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(i as f32 * 2.0, 5.0, 0.0)),
				shape: Shape::Sphere { radius: 0.4 },
				mass: 1.0,
				restitution: e,
				linear_damping: 0.0,
				..Default::default()
			})
			.unwrap(),
		);
	}
	for s in 0..180 {
		w.step(1.0 / 60.0);
		if s > 70 {
			for (i, &h) in hs.iter().enumerate() {
				max_y[i] = max_y[i].max(w.body(h).unwrap().pose.position.y);
			}
		}
	}
	assert!(
		max_y[3] > max_y[2] && max_y[2] > max_y[1] && max_y[1] > max_y[0],
		"restitution ordering: {max_y:?}"
	);
}

#[test]
fn peel_gravity_race() {
	let mut w = world_default();
	let a = w
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(-2.0, 20.0, 0.0)),
			shape: Shape::Sphere { radius: 0.5 },
			mass: 1.0,
			linear_damping: 0.0,
			..Default::default()
		})
		.unwrap();
	let b = w
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(2.0, 20.0, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(1.0),
			},
			mass: 100.0,
			linear_damping: 0.0,
			..Default::default()
		})
		.unwrap();
	step_and_check(&mut w, 60, 0.0, "GravityRace");
	let ya = w.body(a).unwrap().pose.position.y;
	let yb = w.body(b).unwrap().pose.position.y;
	assert!((ya - yb).abs() < 1e-4, "Galileo equivalence violated: ya={ya}, yb={yb}");
}

#[test]
fn peel_box_and_convex_compounds_chain() {
	let mut w = world_default();
	add_ground(&mut w, 25.0);
	let compound = Shape::Compound(Arc::from([
		CompoundChild {
			local_pose: Pose::from_position(Vec3::new(-0.5, 0.0, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::new(0.25, 0.25, 0.25),
			},
		},
		CompoundChild {
			local_pose: Pose::from_position(Vec3::new(0.5, 0.0, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::new(0.25, 0.25, 0.25),
			},
		},
	]));
	for i in 0..8 {
		w.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 1.0 + i as f32 * 0.8, 0.0)),
			shape: compound.clone(),
			mass: 2.0,
			..Default::default()
		})
		.unwrap();
	}
	step_and_check(&mut w, 120, -1.0, "CompoundsChain");
}

#[test]
fn peel_box_on_rotating_planar_mesh() {
	let mut w = world_default();
	let verts = vec![
		Vec3::new(-5.0, 0.0, -5.0),
		Vec3::new(5.0, 0.0, -5.0),
		Vec3::new(5.0, 0.0, 5.0),
		Vec3::new(-5.0, 0.0, 5.0),
	];
	let mesh = Arc::new(StaticMeshData::new(&verts, &[0, 2, 1, 0, 3, 2]).unwrap());
	let plate = w
		.create_body(BodyDesc {
			pose: Pose::IDENTITY,
			shape: Shape::StaticMesh(mesh),
			body_type: BodyType::Kinematic,
			friction: 0.8,
			..Default::default()
		})
		.unwrap();
	w.create_body(BodyDesc {
		pose: Pose::from_position(Vec3::new(1.5, 0.6, 0.0)),
		shape: Shape::Box {
			half_extents: Vec3::splat(0.5),
		},
		mass: 1.0,
		friction: 0.8,
		..Default::default()
	})
	.unwrap();
	for s in 0..90 {
		let q = Quat::from_rotation_y((s as f32) * 0.02);
		w.body_mut(plate)
			.unwrap()
			.move_kinematic_to(&Pose::new(Vec3::ZERO, q), 1.0 / 60.0)
			.unwrap();
		w.step(1.0 / 60.0);
	}
	step_and_check(&mut w, 1, -2.0, "BoxOnRotatingPlanarMesh");
}

#[test]
fn peel_cylinders_rolling_and_stack() {
	let mut w = world_default();
	add_ground(&mut w, 30.0);
	let roller = w
		.create_body(BodyDesc {
			pose: Pose::new(
				Vec3::new(-8.0, 0.6, 3.0),
				Quat::from_rotation_x(std::f32::consts::FRAC_PI_2),
			),
			shape: Shape::Cylinder {
				radius: 0.6,
				half_height: 0.8,
			},
			mass: 3.0,
			friction: 0.5,
			linear_velocity: Vec3::new(8.0, 0.0, 0.0),
			..Default::default()
		})
		.unwrap();
	for i in 0..8 {
		w.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 0.5 + i as f32 * 1.002, 0.0)),
			shape: Shape::Cylinder {
				radius: 0.55,
				half_height: 0.5,
			},
			mass: 1.5,
			friction: 0.6,
			..Default::default()
		})
		.unwrap();
	}
	step_and_check(&mut w, 150, -1.0, "RollingCylinderAndStack");
	assert!(w.body(roller).unwrap().pose.position.x > 2.0);
}

#[test]
fn peel_api_collision_groups_and_torque() {
	let mut w = world_default();
	w.set_acceleration_field(Vec3::ZERO);
	let a = w
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(-2.0, 0.0, 0.0)),
			shape: Shape::Sphere { radius: 0.5 },
			mass: 1.0,
			linear_velocity: Vec3::new(5.0, 0.0, 0.0),
			filter: CollisionFilter {
				layer: 1 << 0,
				mask: 1 << 0,
			},
			..Default::default()
		})
		.unwrap();
	let b = w
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(2.0, 0.0, 0.0)),
			shape: Shape::Sphere { radius: 0.5 },
			mass: 1.0,
			linear_velocity: Vec3::new(-5.0, 0.0, 0.0),
			filter: CollisionFilter {
				layer: 1 << 1,
				mask: 1 << 1,
			},
			..Default::default()
		})
		.unwrap();
	w.body_mut(a).unwrap().apply_torque(Vec3::new(0.0, 10.0, 0.0)).unwrap();
	step_and_check(&mut w, 60, -10.0, "APICollisionGroups");
	// Should pass straight through each other without colliding
	assert!(w.body(a).unwrap().pose.position.x > 1.5);
	assert!(w.body(b).unwrap().pose.position.x < -1.5);
	assert!(w.body(a).unwrap().motion.angular_velocity.y > 0.01);
}
