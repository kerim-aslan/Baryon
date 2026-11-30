// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

//! Integration tests for thread determinism, spatial queries, and body hierarchy.

use baryon_collision::Shape;
use baryon_core::{BodyType, CollisionFilter};
use baryon_dynamics::{BodyDesc, PhysicsWorld};
use baryon_math::{Pose, Quat, Vec3};

fn build_deterministic_scene(threads: usize) -> PhysicsWorld {
	let mut world = PhysicsWorld::new();
	let mut s = *world.settings();
	s.thread_count = threads;
	world.set_settings(s);
	world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));

	world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, -0.5, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::new(30.0, 0.5, 30.0),
			},
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();

	for ix in -1..=1 {
		for h in 0..4 {
			world
				.create_body(BodyDesc {
					pose: Pose::new(
						Vec3::new(ix as f32 * 4.0, (h as f32).mul_add(1.05, 0.6), 0.0),
						Quat::from_rotation_y(0.1 * h as f32),
					),
					shape: Shape::Box {
						half_extents: Vec3::splat(0.45),
					},
					..Default::default()
				})
				.unwrap();
		}
	}
	world
}

type BodySig = (u32, [u32; 3], [u32; 4], [u32; 3]);

fn world_state_signature(world: &PhysicsWorld) -> Vec<BodySig> {
	let mut items: Vec<_> = world
		.iter_bodies()
		.map(|v| {
			let p = v.pose.position;
			let q = v.pose.orientation;
			let vel = v.motion.linear_velocity;
			(
				format!("{:?}", v.handle).len() as u32,
				[p.x.to_bits(), p.y.to_bits(), p.z.to_bits()],
				[q.x.to_bits(), q.y.to_bits(), q.z.to_bits(), q.w.to_bits()],
				[vel.x.to_bits(), vel.y.to_bits(), vel.z.to_bits()],
			)
		})
		.collect();
	items.sort_unstable();
	items
}

#[test]
fn bit_identical_determinism_across_threads() {
	let mut w1 = build_deterministic_scene(1);
	let mut w4 = build_deterministic_scene(4);

	for _ in 0..90 {
		w1.step(1.0 / 60.0);
		w4.step(1.0 / 60.0);
	}
	assert_eq!(world_state_signature(&w1), world_state_signature(&w4));
}

#[cfg(feature = "serde")]
#[test]
fn snapshot_json_roundtrip_preserves_handles_and_determinism() {
	use baryon_dynamics::WorldSnapshot;

	let mut world = build_deterministic_scene(1);
	let first = world.iter_bodies().next().unwrap().handle;
	world.destroy_body(first).unwrap();
	let added = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(6.0, 2.0, 0.0)),
			shape: Shape::Sphere { radius: 0.4 },
			..Default::default()
		})
		.unwrap();
	for _ in 0..60 {
		world.step(1.0 / 60.0);
	}

	let snap = world.save_snapshot();
	let json = serde_json::to_string(&snap).unwrap();
	let decoded: WorldSnapshot = serde_json::from_str(&json).unwrap();
	let mut w_restored = PhysicsWorld::new();
	w_restored.load_snapshot(&decoded);

	assert!(!w_restored.is_body_alive(first));
	assert!(w_restored.is_body_alive(added));

	for _ in 0..45 {
		world.step(1.0 / 60.0);
		w_restored.step(1.0 / 60.0);
	}
	assert_eq!(world_state_signature(&world), world_state_signature(&w_restored));
}

#[test]
fn shared_ref_spatial_queries_kinematic_transfer_and_hierarchy_velocity() {
	let mut world = PhysicsWorld::new();
	world.set_acceleration_field(Vec3::ZERO);

	let b1 = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 0.0, 0.0)),
			shape: Shape::Sphere { radius: 0.5 },
			body_type: BodyType::Static,
			filter: CollisionFilter {
				layer: 1 << 31,
				mask: u32::MAX,
			},
			..Default::default()
		})
		.unwrap();
	world
		.body_mut(b1)
		.unwrap()
		.set_position(Vec3::new(5.0, 0.0, 0.0))
		.unwrap();

	let world_ref: &PhysicsWorld = &world;
	let hit = world_ref
		.raycast(Vec3::new(0.0, 0.0, 0.0), Vec3::X, 20.0, 1 << 31)
		.expect("&self raycast must see moved body immediately");
	assert_eq!(hit.body, Some(b1));
	assert!((hit.distance - 4.5).abs() < 1e-4);

	let hits = world_ref.raycast_all(Vec3::ZERO, Vec3::X, 20.0, 1 << 31);
	assert_eq!(hits.len(), 1);
	assert_eq!(
		world_ref.overlap_sphere(Vec3::new(5.2, 0.0, 0.0), 0.3, u32::MAX),
		vec![b1]
	);
	assert!(
		world_ref
			.sweep_sphere(Vec3::ZERO, 0.5, Vec3::X, 10.0, u32::MAX)
			.is_some()
	);

	let kin = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(-10.0, 0.0, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.5),
			},
			body_type: BodyType::Kinematic,
			..Default::default()
		})
		.unwrap();
	let dyn_box = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(-8.9, 0.0, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.5),
			},
			..Default::default()
		})
		.unwrap();
	for i in 1..=10 {
		let tx = (i as f32).mul_add(0.08, -10.0);
		world
			.body_mut(kin)
			.unwrap()
			.move_kinematic_to(&Pose::from_position(Vec3::new(tx, 0.0, 0.0)), 1.0 / 60.0)
			.unwrap();
		world.step(1.0 / 60.0);
	}
	assert!(world.body(dyn_box).unwrap().motion.linear_velocity.x > 2.0);

	let parent = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 10.0, 0.0)),
			shape: Shape::Sphere { radius: 0.2 },
			linear_velocity: Vec3::ZERO,
			angular_velocity: Vec3::new(0.0, 2.0, 0.0),
			..Default::default()
		})
		.unwrap();
	let child = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(1.0, 10.0, 0.0)),
			shape: Shape::Sphere { radius: 0.2 },
			..Default::default()
		})
		.unwrap();
	world
		.body_mut(child)
		.unwrap()
		.set_parent(Some(parent), Vec3::new(1.0, 0.0, 0.0), Quat::IDENTITY)
		.unwrap();
	assert!(
		world
			.body_mut(parent)
			.unwrap()
			.set_parent(Some(child), Vec3::ZERO, Quat::IDENTITY)
			.is_err()
	);
	world.step(1.0 / 60.0);
	let v_child = world.body(child).unwrap().motion.linear_velocity;
	assert!((v_child.length() - 2.0).abs() < 0.05);
}
