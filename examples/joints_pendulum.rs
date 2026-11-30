// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

//! Demonstrates `JointDesc`, `JointMut`, pendulum constraints, and `JointBreakEvent`.

#![forbid(unsafe_code)]

use baryon::math::{Pose, Vec3};
use baryon::{BodyDesc, BodyType, JointDesc, PhysicsWorld, Shape};

fn main() {
	let mut world = PhysicsWorld::new();
	world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));

	// Rigid pendulum swinging on a distance joint
	let pivot = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 6.0, 0.0)),
			shape: Shape::Sphere { radius: 0.2 },
			body_type: BodyType::Static,
			..Default::default()
		})
		.expect("pivot creation succeeds");
	let bob = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(2.0, 6.0, 0.0)),
			shape: Shape::Sphere { radius: 0.25 },
			mass: 2.0,
			linear_damping: 0.0,
			..Default::default()
		})
		.expect("bob creation succeeds");
	let pendulum_joint = world
		.create_joint(JointDesc::distance(pivot, bob, 2.0))
		.expect("distance joint creation succeeds");

	// Breakable fixed bracket holding a heavy block
	let bracket = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(6.0, 6.0, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.25),
			},
			body_type: BodyType::Static,
			..Default::default()
		})
		.expect("bracket creation succeeds");
	let load = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(6.0, 5.0, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.35),
			},
			mass: 20.0,
			..Default::default()
		})
		.expect("load creation succeeds");
	let breakable_joint = world
		.create_joint(
			JointDesc::fixed(bracket, load)
				.with_collide_connected(false)
				.with_break_force(40.0, 40.0),
		)
		.expect("fixed joint creation succeeds");

	// Adjust break impulse slightly via JointMut after creation
	world
		.joint_mut(breakable_joint)
		.expect("joint handle alive")
		.set_break_impulse(200.0);

	let dt = 1.0 / 60.0;
	let mut broke_at_step = None;
	for step in 1..=90 {
		world.step(dt);
		for ev in world.last_joint_break_events() {
			if ev.joint == breakable_joint && broke_at_step.is_none() {
				broke_at_step = Some(step);
			}
		}
	}

	let dist = (world.body(bob).unwrap().pose.position - world.body(pivot).unwrap().pose.position).length();
	println!(
		"Pendulum distance after 1.5s: {dist:.4} m (broken = {})",
		world.joint(pendulum_joint).unwrap().common.is_broken
	);
	println!(
		"Overloaded fixed joint broke at step {:?} (load y = {:.3} m)",
		broke_at_step,
		world.body(load).unwrap().pose.position.y
	);
	assert!((dist - 2.0).abs() < 0.2);
	assert!(broke_at_step.is_some());
}
