// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

//! Showcase integration tests demonstrating Baryon's physical accuracy, stability,
//! continuous collision detection (CCD), and multi-thread bit-exact determinism.

#![forbid(unsafe_code)]

use baryon::math::{Pose, Quat, Vec3};
use baryon::{BodyDesc, BodyType, JointDesc, PhysicsWorld, Shape, SimulationSettings};

#[test]
fn showcase_free_fall_kinematic_exactness() {
	let mut world = PhysicsWorld::new();
	let g = 9.81_f32;
	world.set_acceleration_field(Vec3::new(0.0, -g, 0.0));

	let ball = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 20.0, 0.0)),
			shape: Shape::Sphere { radius: 0.5 },
			mass: 1.0,
			linear_damping: 0.0,
			angular_damping: 0.0,
			..Default::default()
		})
		.unwrap();

	let dt = 1.0 / 60.0;
	for _ in 0..60 {
		world.step(dt);
	}

	let y = world.body(ball).unwrap().pose.position.y;
	// Semi-implicit Euler over 60 steps at dt = 1/60s: y_60 = 20 - g * dt^2 * 60 * 61 / 2
	let expected_si = (0.5 * g * 1.0).mul_add(-(61.0 / 60.0), 20.0);
	let err = (y - expected_si).abs();
	assert!(err < 1e-4, "free-fall semi-implicit error too large: {err}");
}

#[test]
fn showcase_inclined_plane_static_and_kinetic_friction() {
	let angle = 20.0_f32.to_radians();
	let ramp_rot = Quat::from_rotation_z(-angle);

	// Static friction: mu = 0.5 > tan(20 deg) ~= 0.364 -> must hold with virtually zero slip.
	let mut static_world = PhysicsWorld::new();
	static_world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
	static_world
		.create_body(BodyDesc {
			pose: Pose::new(Vec3::ZERO, ramp_rot),
			shape: Shape::Box {
				half_extents: Vec3::new(15.0, 0.5, 5.0),
			},
			body_type: BodyType::Static,
			friction: 0.5,
			..Default::default()
		})
		.unwrap();

	let normal = ramp_rot * Vec3::Y;
	let start_pos = normal * 1.0;
	let box_static = static_world
		.create_body(BodyDesc {
			pose: Pose::new(start_pos, ramp_rot),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.5),
			},
			mass: 2.0,
			friction: 0.5,
			..Default::default()
		})
		.unwrap();

	for _ in 0..180 {
		static_world.step(1.0 / 60.0);
	}
	let end_pos = static_world.body(box_static).unwrap().pose.position;
	let slip = (end_pos - start_pos).length();
	assert!(slip < 2.5e-3, "static incline box slipped by {slip} m");

	// Kinetic friction: mu = 0.2 < tan(20 deg) -> slides at a = g (sin(theta) - mu cos(theta)).
	let mut kinetic_world = PhysicsWorld::new();
	kinetic_world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
	kinetic_world
		.create_body(BodyDesc {
			pose: Pose::new(Vec3::ZERO, ramp_rot),
			shape: Shape::Box {
				half_extents: Vec3::new(20.0, 0.5, 5.0),
			},
			body_type: BodyType::Static,
			friction: 0.2,
			..Default::default()
		})
		.unwrap();

	let box_kinetic = kinetic_world
		.create_body(BodyDesc {
			pose: Pose::new(start_pos, ramp_rot),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.5),
			},
			mass: 2.0,
			friction: 0.2,
			linear_damping: 0.0,
			angular_damping: 0.0,
			..Default::default()
		})
		.unwrap();

	for _ in 0..60 {
		kinetic_world.step(1.0 / 60.0);
	}
	let speed = kinetic_world.body(box_kinetic).unwrap().motion.linear_velocity.length();
	let expected_speed = 9.81 * 0.2f32.mul_add(-angle.cos(), angle.sin()) * 1.0;
	let speed_err = (speed - expected_speed).abs();
	assert!(
		speed_err < 0.05,
		"kinetic incline speed {speed:.4} vs expected {expected_speed:.4}"
	);
}

#[test]
fn showcase_10_box_stack_stability_and_sleep() {
	let mut world = PhysicsWorld::new();
	world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));

	world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, -0.5, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::new(10.0, 0.5, 10.0),
			},
			body_type: BodyType::Static,
			friction: 0.7,
			..Default::default()
		})
		.unwrap();

	let mut stack = Vec::with_capacity(10);
	for i in 0..10 {
		let y = 0.5 + (i as f32);
		let h = world
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(0.0, y, 0.0)),
				shape: Shape::Box {
					half_extents: Vec3::splat(0.5),
				},
				mass: 1.0,
				friction: 0.7,
				..Default::default()
			})
			.unwrap();
		stack.push(h);
	}

	for _ in 0..300 {
		world.step(1.0 / 60.0);
	}

	let top = world.body(stack[9]).unwrap();
	let sag = (9.5 - top.pose.position.y).abs();
	let lateral = Vec3::new(top.pose.position.x, 0.0, top.pose.position.z).length();
	let sleeping_count = stack.iter().filter(|&&h| world.body(h).unwrap().is_sleeping()).count();

	assert!(sag < 0.08, "10-box stack sagged too much: {sag:.4} m");
	assert!(lateral < 0.05, "10-box stack drifted laterally: {lateral:.4} m");
	assert_eq!(sleeping_count, 10, "all 10 stacked boxes should sleep cleanly");
}

#[test]
fn showcase_50_to_1_heavy_wrecking_ball_chain() {
	let mut world = PhysicsWorld::new();
	world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));

	let anchor = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 12.0, 0.0)),
			shape: Shape::Sphere { radius: 0.25 },
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();

	let mut prev = anchor;
	let mut bodies = vec![anchor];
	for i in 0..6 {
		let is_ball = i == 5;
		let body = world
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(0.0, 12.0 - ((i + 1) as f32), 0.0)),
				shape: if is_ball {
					Shape::Sphere { radius: 0.65 }
				} else {
					Shape::Box {
						half_extents: Vec3::new(0.14, 0.42, 0.14),
					}
				},
				mass: if is_ball { 50.0 } else { 1.0 },
				..Default::default()
			})
			.unwrap();

		let mut jd = JointDesc::ball_socket(prev, body);
		jd.local_anchor_a = Vec3::new(0.0, -0.5, 0.0);
		jd.local_anchor_b = Vec3::new(0.0, 0.5, 0.0);
		world.create_joint(jd).unwrap();

		bodies.push(body);
		prev = body;
	}

	for _ in 0..180 {
		world.step(1.0 / 60.0);
	}

	let mut max_gap = 0.0_f32;
	for (_, joint) in world.iter_joints() {
		let pa = world
			.body(joint.common.body_a)
			.unwrap()
			.pose
			.transform_point(joint.common.local_anchor_a);
		let pb = world
			.body(joint.common.body_b)
			.unwrap()
			.pose
			.transform_point(joint.common.local_anchor_b);
		max_gap = max_gap.max((pa - pb).length());
	}

	assert!(
		max_gap < 0.005,
		"50:1 heavy chain joint separation exceeded 5 mm: {max_gap:.5} m"
	);
}

#[test]
fn showcase_200mps_supersonic_thin_wall_ccd() {
	let mut world = PhysicsWorld::new();
	world.set_acceleration_field(Vec3::ZERO);

	// 4 cm thick static wall at x = 0.
	world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::ZERO),
			shape: Shape::Box {
				half_extents: Vec3::new(0.02, 5.0, 5.0),
			},
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();

	let bullet = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(-4.0, 0.0, 0.0)),
			shape: Shape::Sphere { radius: 0.2 },
			mass: 1.0,
			linear_velocity: Vec3::new(200.0, 0.0, 0.0),
			use_ccd: true,
			..Default::default()
		})
		.unwrap();

	for _ in 0..10 {
		world.step(1.0 / 60.0);
	}

	let x = world.body(bullet).unwrap().pose.position.x;
	assert!(x < 0.0, "200 m/s projectile tunneled through 4cm wall: x = {x:.4}");
}

#[test]
fn showcase_1t_vs_4t_bit_identical_determinism() {
	let run_pile = |threads: usize| -> Vec<Pose> {
		let mut world = PhysicsWorld::new();
		world.set_settings(SimulationSettings {
			thread_count: threads,
			..Default::default()
		});
		world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));

		world
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(0.0, -0.5, 0.0)),
				shape: Shape::Box {
					half_extents: Vec3::new(20.0, 0.5, 20.0),
				},
				body_type: BodyType::Static,
				..Default::default()
			})
			.unwrap();

		let mut handles = Vec::with_capacity(64);
		for y in 0..4 {
			for x in 0..4 {
				for z in 0..4 {
					let h = world
						.create_body(BodyDesc {
							pose: Pose::from_position(Vec3::new(
								(x as f32 - 1.5) * 1.05,
								(y as f32).mul_add(1.1, 0.6),
								(z as f32 - 1.5) * 1.05,
							)),
							shape: Shape::Box {
								half_extents: Vec3::splat(0.45),
							},
							..Default::default()
						})
						.unwrap();
					handles.push(h);
				}
			}
		}

		for _ in 0..90 {
			world.step(1.0 / 60.0);
		}
		handles.into_iter().map(|h| *world.body(h).unwrap().pose).collect()
	};

	let poses_1t = run_pile(1);
	let poses_4t = run_pile(4);
	assert_eq!(poses_1t.len(), poses_4t.len());
	for (i, (a, b)) in poses_1t.iter().zip(poses_4t.iter()).enumerate() {
		assert_eq!(a.position.to_array(), b.position.to_array(), "pos mismatch at {i}");
		assert_eq!(
			a.orientation.to_array(),
			b.orientation.to_array(),
			"rot mismatch at {i}"
		);
	}
}
