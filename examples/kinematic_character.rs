// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

//! Minimal kinematic character controller (KCC) walking across a floor, stepping up a curb,
//! and sliding against a wall at 60 Hz.

#![forbid(unsafe_code)]

use baryon::math::{Pose, Vec3};
use baryon::{BodyDesc, BodyType, CharacterControllerConfig, KinematicCharacterController, PhysicsWorld, Shape};

fn main() {
	let mut world = PhysicsWorld::new();
	world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));

	// Static floor (top surface at y = 0.0).
	world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, -0.5, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::new(15.0, 0.5, 15.0),
			},
			body_type: BodyType::Static,
			..Default::default()
		})
		.expect("static floor creation succeeds");

	// Low step/curb (height = 0.25 m, top at y = 0.25 m) starting at x = 2.0.
	world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(3.5, 0.125, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::new(1.5, 0.125, 3.0),
			},
			body_type: BodyType::Static,
			..Default::default()
		})
		.expect("step creation succeeds");

	// Wall blocking forward motion at x = 5.0.
	world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(5.5, 1.5, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::new(0.5, 1.5, 3.0),
			},
			body_type: BodyType::Static,
			..Default::default()
		})
		.expect("wall creation succeeds");

	// Body-backed kinematic capsule: radius = 0.35 m, shaft height = 1.1 m (total height = 1.8 m).
	let capsule_half_ext = 0.9;
	let char_body = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, capsule_half_ext + 0.02, 0.0)),
			shape: Shape::Capsule {
				radius: 0.35,
				height: 1.1,
			},
			body_type: BodyType::Kinematic,
			..Default::default()
		})
		.expect("character body creation succeeds");

	let config = CharacterControllerConfig {
		max_step_height: 0.35,
		snap_to_ground_distance: 0.25,
		..Default::default()
	};
	let mut controller =
		KinematicCharacterController::from_body(&world, char_body, config).expect("KCC creation succeeds");

	let dt = 1.0 / 60.0;
	let mut vertical_speed = 0.0_f32;
	let mut ever_stepped_up = false;
	let mut ever_hit_wall = false;

	for _ in 0..150 {
		let horizontal = Vec3::new(3.0, 0.0, 0.0);
		let desired_disp = (horizontal + Vec3::new(0.0, vertical_speed, 0.0)) * dt;
		let result = controller.move_character(&mut world, desired_disp, dt);

		if result.ground.grounded {
			vertical_speed = 0.0;
		} else {
			vertical_speed -= 9.81 * dt;
		}
		ever_stepped_up |= result.stepped_up;
		ever_hit_wall |= result.hit_wall;

		world.step(dt);
	}

	let final_pose = controller.pose();
	println!(
		"KCC after 2.5s: pos = ({:.3}, {:.3}, {:.3}), grounded = {}, stepped_up = {}, hit_wall = {}",
		final_pose.position.x,
		final_pose.position.y,
		final_pose.position.z,
		controller.ground_state().grounded,
		ever_stepped_up,
		ever_hit_wall
	);
	assert!(controller.ground_state().grounded);
	assert!(ever_stepped_up);
	assert!(ever_hit_wall);
	assert!(final_pose.position.y > 1.1);
}
