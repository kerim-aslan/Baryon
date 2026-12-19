// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

//! Demonstrates `ContactFilter`, `ContactModify` conveyor motion, triggers, and spatial queries.

#![forbid(unsafe_code)]

use baryon::math::{Pose, Vec3};
use baryon::world::{ContactFilter, ContactFilterContext, ContactModify, ContactModifyContext};
use baryon::{BodyDesc, BodyHandle, BodyType, CollisionEvent, PhysicsWorld, Shape};

struct PassCrateFilter {
	crate_id: BodyHandle,
	gate_id: BodyHandle,
}

impl ContactFilter for PassCrateFilter {
	fn should_collide(&self, ctx: &ContactFilterContext<'_>) -> bool {
		!((ctx.body_a == self.crate_id && ctx.body_b == self.gate_id)
			|| (ctx.body_a == self.gate_id && ctx.body_b == self.crate_id))
	}
}

struct ConveyorBelt {
	belt_id: BodyHandle,
	speed_x: f32,
}

impl ContactModify for ConveyorBelt {
	fn modify_contacts(&self, ctx: &mut ContactModifyContext<'_>) -> bool {
		if ctx.manifold.body_a == self.belt_id || ctx.manifold.body_b == self.belt_id {
			let sign = if ctx.manifold.body_a == self.belt_id { -1.0 } else { 1.0 };
			ctx.manifold.tangent_velocity = Vec3::new(self.speed_x * sign, 0.0, 0.0);
			ctx.manifold.set_friction_override(Some(0.95));
		}
		true
	}
}

fn main() {
	let mut world = PhysicsWorld::new();
	world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));

	let belt = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, -0.5, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::new(15.0, 0.5, 3.0),
			},
			body_type: BodyType::Static,
			..Default::default()
		})
		.expect("belt creation succeeds");

	let gate = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 0.75, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::new(0.2, 0.75, 3.0),
			},
			body_type: BodyType::Static,
			..Default::default()
		})
		.expect("gate creation succeeds");

	let parcel = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(-2.0, 0.45, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.4),
			},
			mass: 1.0,
			..Default::default()
		})
		.expect("parcel creation succeeds");

	let sensor = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(1.5, 0.6, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::new(0.4, 0.6, 0.8),
			},
			body_type: BodyType::Static,
			is_trigger: true,
			..Default::default()
		})
		.expect("sensor creation succeeds");

	world.set_contact_filter(Some(Box::new(PassCrateFilter {
		crate_id: parcel,
		gate_id: gate,
	})));
	world.set_contact_modify(Some(Box::new(ConveyorBelt {
		belt_id: belt,
		speed_x: 4.0,
	})));

	let mut triggered = false;
	for _ in 0..90 {
		world.step(1.0 / 60.0);
		for ev in world.last_collision_events() {
			if let CollisionEvent::TriggerEnter { body_a, body_b } = *ev
				&& ((body_a == parcel && body_b == sensor) || (body_a == sensor && body_b == parcel))
			{
				triggered = true;
			}
		}
	}

	let parcel_x = world.body(parcel).unwrap().pose.position.x;
	let ray_hit = world
		.raycast(Vec3::new(parcel_x, 5.0, 0.0), Vec3::NEG_Y, 10.0, u32::MAX)
		.expect("overhead raycast locates parcel");
	let sweep_hit = world
		.sweep_sphere(Vec3::new(-5.0, 0.5, 0.0), 0.25, Vec3::X, 10.0, u32::MAX)
		.expect("sweep hits gate");

	println!("Parcel x = {parcel_x:.3} m, trigger entered = {triggered}");
	println!(
		"Raycast body = {:?}, distance = {:.3} m",
		ray_hit.body, ray_hit.distance
	);
	println!(
		"Sweep hit = {:?}, distance = {:.3} m",
		sweep_hit.body, sweep_hit.distance
	);
	assert!(triggered && parcel_x > 1.0);
}
