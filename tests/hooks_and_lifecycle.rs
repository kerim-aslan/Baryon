// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

//! Integration tests for `ContactFilter`, `ContactModify`, generational handle recycling,
//! `PhysicsWorld::clear`, and `WorldSnapshot` persistence.

#![forbid(unsafe_code)]

mod common;

use baryon::math::{Pose, Vec3};
use baryon::world::{ContactFilter, ContactFilterContext, ContactModify, ContactModifyContext};
use baryon::{BodyDesc, BodyHandle, JointDesc, PhysicsError, PhysicsWorld, Shape};
use common::{DT, add_dynamic_box, add_dynamic_sphere, add_static_box};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

struct RejectPairFilter {
	a: BodyHandle,
	b: BodyHandle,
	called: Arc<AtomicBool>,
}

impl ContactFilter for RejectPairFilter {
	fn should_collide(&self, ctx: &ContactFilterContext<'_>) -> bool {
		self.called.store(true, Ordering::Relaxed);
		!((ctx.body_a == self.a && ctx.body_b == self.b) || (ctx.body_a == self.b && ctx.body_b == self.a))
	}
}

struct RejectAllFilter;
impl ContactFilter for RejectAllFilter {
	fn should_collide(&self, _ctx: &ContactFilterContext<'_>) -> bool {
		false
	}
}

struct OverrideMaterialModify {
	accept: bool,
	friction: Option<f32>,
	restitution: Option<f32>,
	rolling_friction: Option<f32>,
	tangent_velocity: Vec3,
}

impl ContactModify for OverrideMaterialModify {
	fn modify_contacts(&self, ctx: &mut ContactModifyContext<'_>) -> bool {
		ctx.manifold.set_friction_override(self.friction);
		ctx.manifold.set_restitution_override(self.restitution);
		ctx.manifold.set_rolling_friction_override(self.rolling_friction);
		ctx.manifold.tangent_velocity = self.tangent_velocity;
		self.accept
	}
}

#[test]
fn contact_filter_rejects_pair_and_clearing_restores_collision() {
	let mut world = PhysicsWorld::new();
	world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
	let _floor = add_static_box(&mut world, Vec3::new(0.0, -0.5, 0.0), Vec3::new(10.0, 0.5, 10.0));
	let ball = add_dynamic_sphere(&mut world, Vec3::new(0.0, 0.8, 0.0), 0.5, 1.0);

	world.set_contact_filter(Some(Box::new(RejectAllFilter)));
	for _ in 0..45 {
		world.step(DT);
	}
	assert!(world.body(ball).unwrap().pose.position.y < -1.0);
	assert!(world.manifolds().is_empty());
	assert!(world.last_collision_events().is_empty());
	assert_eq!(world.last_step_profile().manifold_count, 0);

	world
		.body_mut(ball)
		.unwrap()
		.set_position(Vec3::new(0.0, 0.8, 0.0))
		.unwrap();
	world.body_mut(ball).unwrap().set_linear_velocity(Vec3::ZERO).unwrap();
	world.set_contact_filter(None);

	for _ in 0..45 {
		world.step(DT);
	}
	let y = world.body(ball).unwrap().pose.position.y;
	assert!(y >= 0.4, "clearing filter should restore floor collision, got y={y}");
	assert!(!world.manifolds().is_empty());
}

#[test]
fn contact_filter_selective_pair_rejection() {
	let mut world = PhysicsWorld::new();
	let wall = add_static_box(&mut world, Vec3::ZERO, Vec3::new(0.2, 2.0, 2.0));
	let mover = add_dynamic_sphere(&mut world, Vec3::new(-1.0, 0.0, 0.0), 0.4, 1.0);
	{
		let mut bm = world.body_mut(mover).unwrap();
		bm.set_damping(0.0, 0.0).unwrap();
		bm.set_linear_velocity(Vec3::new(10.0, 0.0, 0.0)).unwrap();
	}

	let called = Arc::new(AtomicBool::new(false));
	world.set_contact_filter(Some(Box::new(RejectPairFilter {
		a: wall,
		b: mover,
		called: Arc::clone(&called),
	})));

	for _ in 0..15 {
		world.step(DT);
	}

	assert!(called.load(Ordering::Relaxed));
	assert!(world.manifolds().is_empty());
	assert!(world.body(mover).unwrap().pose.position.x > 1.0);
}

#[test]
fn contact_modify_friction_restitution_conveyor_and_discard() {
	// 1) Friction override: 0.0 vs 5.0
	let run_slide = |friction_override: f32| -> f32 {
		let mut world = PhysicsWorld::new();
		world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
		add_static_box(&mut world, Vec3::new(0.0, -0.5, 0.0), Vec3::new(20.0, 0.5, 20.0));
		let slider = world
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(0.0, 0.5, 0.0)),
				shape: Shape::Box {
					half_extents: Vec3::splat(0.5),
				},
				friction: 0.8,
				linear_velocity: Vec3::new(6.0, 0.0, 0.0),
				linear_damping: 0.0,
				..Default::default()
			})
			.unwrap();

		world.set_contact_modify(Some(Box::new(OverrideMaterialModify {
			accept: true,
			friction: Some(friction_override),
			restitution: Some(0.0),
			rolling_friction: Some(0.0),
			tangent_velocity: Vec3::ZERO,
		})));
		for _ in 0..30 {
			world.step(DT);
		}
		world.body(slider).unwrap().pose.position.x
	};
	assert!(run_slide(0.0) > run_slide(5.0) + 1.0);

	// 2) Restitution override
	let mut bounce_w = PhysicsWorld::new();
	bounce_w.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
	let floor = add_static_box(&mut bounce_w, Vec3::new(0.0, -0.5, 0.0), Vec3::new(10.0, 0.5, 10.0));
	bounce_w.body_mut(floor).unwrap().set_material(0.2, 0.0).unwrap();
	let ball = add_dynamic_sphere(&mut bounce_w, Vec3::new(0.0, 2.0, 0.0), 0.5, 1.0);
	{
		let mut bm = bounce_w.body_mut(ball).unwrap();
		bm.set_material(0.2, 0.0).unwrap();
		bm.set_damping(0.0, 0.0).unwrap();
	}
	bounce_w.set_contact_modify(Some(Box::new(OverrideMaterialModify {
		accept: true,
		friction: None,
		restitution: Some(0.9),
		rolling_friction: None,
		tangent_velocity: Vec3::ZERO,
	})));
	let mut rebounded = false;
	for _ in 0..60 {
		bounce_w.step(DT);
		if bounce_w.body(ball).unwrap().motion.linear_velocity.y > 1.0 {
			rebounded = true;
			break;
		}
	}
	assert!(rebounded);

	// 3) Conveyor tangent velocity + discard on false + restore on None
	let mut belt_w = PhysicsWorld::new();
	belt_w.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
	add_static_box(&mut belt_w, Vec3::new(0.0, -0.5, 0.0), Vec3::new(30.0, 0.5, 10.0));
	let cargo = belt_w
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 0.5, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.5),
			},
			friction: 1.0,
			linear_damping: 0.0,
			..Default::default()
		})
		.unwrap();

	belt_w.set_contact_modify(Some(Box::new(OverrideMaterialModify {
		accept: true,
		friction: Some(1.0),
		restitution: None,
		rolling_friction: Some(0.25),
		tangent_velocity: Vec3::new(-8.0, 0.0, 0.0),
	})));
	for _ in 0..30 {
		belt_w.step(DT);
	}
	let vx_belt = belt_w.body(cargo).unwrap().motion.linear_velocity.x;
	assert!(vx_belt > 1.0 && belt_w.body(cargo).unwrap().pose.position.x > 0.2);

	belt_w.set_contact_modify(None);
	for _ in 0..60 {
		belt_w.step(DT);
	}
	assert!(belt_w.body(cargo).unwrap().motion.linear_velocity.x < vx_belt);

	belt_w.set_contact_modify(Some(Box::new(OverrideMaterialModify {
		accept: false,
		friction: None,
		restitution: None,
		rolling_friction: None,
		tangent_velocity: Vec3::ZERO,
	})));
	for _ in 0..30 {
		belt_w.step(DT);
	}
	assert!(belt_w.manifolds().is_empty());
	assert!(belt_w.body(cargo).unwrap().pose.position.y < 0.0);
}

#[test]
fn generational_handle_recycling_clear_and_snapshot_lifecycle() {
	let mut world = PhysicsWorld::new();
	let mut handles = Vec::with_capacity(64);
	for i in 0..64 {
		handles.push(add_dynamic_box(
			&mut world,
			Vec3::new((i as f32) * 2.0, 1.0, 0.0),
			Vec3::splat(0.4),
			1.0,
		));
	}
	assert_eq!(world.body_count(), 64);

	let mut destroyed = Vec::new();
	for (i, &h) in handles.iter().enumerate() {
		if i % 2 == 0 {
			world.destroy_body(h).unwrap();
			destroyed.push(h);
		}
	}
	assert_eq!(world.body_count(), 32);

	let mut recycled = Vec::new();
	for i in 0..32 {
		recycled.push(add_dynamic_sphere(
			&mut world,
			Vec3::new((i as f32) * 2.0, 5.0, 0.0),
			0.3,
			1.0,
		));
	}
	assert_eq!(world.body_count(), 64);

	for old in destroyed {
		assert!(!world.is_body_alive(old));
		assert!(matches!(world.body(old), Err(PhysicsError::BodyNotFound)));
		assert!(matches!(world.body_mut(old), Err(PhysicsError::BodyNotFound)));
		assert_eq!(world.destroy_body(old), Err(PhysicsError::BodyNotFound));
	}
	for h in &recycled {
		assert!(world.is_body_alive(*h));
	}

	let jh = world
		.create_joint(JointDesc::distance(recycled[0], recycled[1], 2.0))
		.unwrap();
	assert_eq!(world.joint_count(), 1);

	#[cfg(feature = "serde")]
	{
		world.step(DT);
		let snap = world.save_snapshot();
		let h_extra = add_dynamic_box(&mut world, Vec3::new(0.0, 20.0, 0.0), Vec3::splat(0.5), 1.0);
		world.destroy_body(recycled[0]).unwrap();
		world.load_snapshot(&snap);
		assert_eq!(world.body_count(), 64);
		assert!(!world.is_body_alive(h_extra));
		assert!(world.is_body_alive(recycled[0]));
		assert!(world.joint(jh).is_ok());
	}

	world.clear();
	assert_eq!(world.body_count(), 0);
	assert_eq!(world.joint_count(), 0);
	assert!(world.manifolds().is_empty());
	assert!(matches!(world.joint(jh), Err(PhysicsError::JointNotFound)));
	for h in recycled {
		assert!(!world.is_body_alive(h));
	}
}
