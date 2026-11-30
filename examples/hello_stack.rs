// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

//! Minimal 5-box vertical stack settling onto a static ground plane at 60 Hz.

#![forbid(unsafe_code)]

use baryon::math::{Pose, Vec3};
use baryon::{BodyDesc, BodyType, PhysicsWorld, Shape};

fn main() {
	let mut world = PhysicsWorld::new();
	world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));

	world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, -0.5, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::new(10.0, 0.5, 10.0),
			},
			body_type: BodyType::Static,
			friction: 0.6,
			..Default::default()
		})
		.expect("static floor creation succeeds");

	let mut boxes = Vec::with_capacity(5);
	for level in 0..5 {
		let y = (level as f32).mul_add(1.02, 0.55);
		let handle = world
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(0.0, y, 0.0)),
				shape: Shape::Box {
					half_extents: Vec3::splat(0.5),
				},
				mass: 1.0,
				friction: 0.6,
				..Default::default()
			})
			.expect("dynamic box creation succeeds");
		boxes.push(handle);
	}

	let dt = 1.0 / 60.0;
	for _ in 0..180 {
		world.step(dt);
	}

	println!("Settled 5-box stack after 3.0s:");
	for (idx, &handle) in boxes.iter().enumerate() {
		let view = world.body(handle).expect("box handle still alive");
		println!(
			"  box[{idx}]: y = {:.4} m, sleeping = {}",
			view.pose.position.y,
			view.is_sleeping()
		);
		assert!(view.pose.position.y > 0.0);
	}
}
