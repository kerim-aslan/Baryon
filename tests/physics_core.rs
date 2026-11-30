// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

//! Core physics integration tests exercising the top-level `baryon` API.

#![forbid(unsafe_code)]

mod common;

use baryon::collision::{CollisionInfo, CompoundChild, DynamicBvh, HeightfieldData, NarrowPhase, StaticMeshData, Triangle};
use baryon::math::{Aabb, Pose, Quat, Vec3};
use baryon::{BodyDesc, BodyType, CollisionEvent, CollisionFilter, JointDesc, LockAxis, PhysicsWorld, Shape};
use common::{
	DT, add_dynamic_box, add_dynamic_sphere, add_static_box, assert_worlds_bit_identical, measure_profile_summary,
	world_with_threads,
};
use std::sync::Arc;

#[test]
fn create_all_ten_shape_variants_and_validate() {
	let mut world = PhysicsWorld::new();

	let mesh_verts = vec![
		Vec3::new(-1.0, 0.0, -1.0),
		Vec3::new(1.0, 0.0, -1.0),
		Vec3::new(1.0, 0.0, 1.0),
		Vec3::new(-1.0, 0.0, 1.0),
	];
	let mesh_indices = vec![0, 2, 1, 0, 3, 2];
	let static_mesh = Arc::new(StaticMeshData::new(&mesh_verts, &mesh_indices).expect("valid static mesh"));
	let heightfield = Arc::new(HeightfieldData::new(4, 4, 1.0, vec![0.0; 16], true));
	let compound = vec![
		CompoundChild::new(
			Shape::Sphere { radius: 0.3 },
			Pose::from_position(Vec3::new(-0.3, 0.0, 0.0)),
		),
		CompoundChild::new(
			Shape::Box {
				half_extents: Vec3::splat(0.25),
			},
			Pose::from_position(Vec3::new(0.3, 0.0, 0.0)),
		),
	];
	let hull_verts = vec![
		Vec3::new(-0.5, -0.5, -0.5),
		Vec3::new(0.5, -0.5, -0.5),
		Vec3::new(0.5, -0.5, 0.5),
		Vec3::new(-0.5, -0.5, 0.5),
		Vec3::new(0.0, 0.7, 0.0),
	];

	let shapes: Vec<(Shape, BodyType)> = vec![
		(Shape::Sphere { radius: 0.5 }, BodyType::Dynamic),
		(
			Shape::Box {
				half_extents: Vec3::new(0.4, 0.5, 0.6),
			},
			BodyType::Dynamic,
		),
		(
			Shape::Capsule {
				radius: 0.3,
				height: 0.8,
			},
			BodyType::Dynamic,
		),
		(
			Shape::Cylinder {
				radius: 0.4,
				half_height: 0.5,
			},
			BodyType::Dynamic,
		),
		(
			Shape::Cone {
				radius: 0.4,
				height: 0.9,
			},
			BodyType::Dynamic,
		),
		(Shape::convex_hull(hull_verts), BodyType::Dynamic),
		(
			Shape::Triangle(Triangle::new(
				Vec3::new(-1.0, 0.0, 0.0),
				Vec3::new(1.0, 0.0, 0.0),
				Vec3::new(0.0, 0.0, 1.0),
			)),
			BodyType::Static,
		),
		(Shape::StaticMesh(static_mesh), BodyType::Static),
		(Shape::Heightfield(heightfield), BodyType::Static),
		(Shape::compound(compound), BodyType::Dynamic),
	];

	for (idx, (shape, body_type)) in shapes.into_iter().enumerate() {
		shape.validate().expect("shape must validate");
		assert!(shape.volume_estimate() >= 0.0);
		let aabb = shape.compute_local_aabb();
		assert!(aabb.min.is_finite() && aabb.max.is_finite());

		let h = world
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new((idx as f32) * 3.0, 2.0, 0.0)),
				shape,
				body_type,
				..Default::default()
			})
			.expect("body creation must succeed");
		assert!(world.is_body_alive(h));
	}

	assert_eq!(world.body_count(), 10);
	world.step(DT);
	assert_eq!(world.body_count(), 10);
}

#[test]
fn body_types_static_kinematic_and_dynamic() {
	let mut world = PhysicsWorld::new();
	world.set_acceleration_field(Vec3::new(0.0, -10.0, 0.0));

	let static_b = add_static_box(&mut world, Vec3::new(-3.0, 0.0, 0.0), Vec3::splat(0.5));
	let kin_b = world
		.create_body(BodyDesc {
			pose: Pose::IDENTITY,
			shape: Shape::Box {
				half_extents: Vec3::splat(0.5),
			},
			body_type: BodyType::Kinematic,
			..Default::default()
		})
		.expect("kinematic body");
	let dyn_b = add_dynamic_box(&mut world, Vec3::new(3.0, 2.0, 0.0), Vec3::splat(0.5), 2.0);

	world
		.body_mut(kin_b)
		.unwrap()
		.move_kinematic_to(&Pose::from_position(Vec3::new(0.0, 1.0, 0.0)), DT)
		.expect("move_kinematic_to");
	world.step(DT);

	assert_eq!(world.body(static_b).unwrap().pose.position, Vec3::new(-3.0, 0.0, 0.0));
	assert!((world.body(kin_b).unwrap().pose.position.y - 1.0).abs() < 1e-4);
	assert!(world.body(dyn_b).unwrap().pose.position.y < 2.0);
	assert!(world.body(dyn_b).unwrap().motion.linear_velocity.y < 0.0);
}

#[test]
fn forces_torques_and_impulses_at_point() {
	let mut world = PhysicsWorld::new();
	let b1 = add_dynamic_box(&mut world, Vec3::new(-4.0, 0.0, 0.0), Vec3::splat(0.5), 2.0);
	let b2 = add_dynamic_box(&mut world, Vec3::new(4.0, 0.0, 0.0), Vec3::splat(0.5), 2.0);
	world.body_mut(b1).unwrap().set_damping(0.0, 0.0).unwrap();
	world.body_mut(b2).unwrap().set_damping(0.0, 0.0).unwrap();

	world
		.body_mut(b1)
		.unwrap()
		.apply_force(Vec3::new(20.0, 0.0, 0.0))
		.unwrap();
	world
		.body_mut(b1)
		.unwrap()
		.apply_torque(Vec3::new(0.0, 5.0, 0.0))
		.unwrap();
	world
		.body_mut(b2)
		.unwrap()
		.apply_impulse_at_point(Vec3::new(0.0, 4.0, 0.0), Vec3::new(4.5, 0.0, 0.0))
		.unwrap();

	world.step(DT);

	let v1 = world.body(b1).unwrap();
	let v2 = world.body(b2).unwrap();
	assert!(v1.motion.linear_velocity.x > 0.0);
	assert!(v1.motion.angular_velocity.y > 0.0);
	assert!((v2.motion.linear_velocity.y - 2.0).abs() < 1e-4);
	assert!(v2.motion.angular_velocity.z > 0.0);
}

#[test]
fn material_restitution_and_friction_behavior() {
	let mut world = PhysicsWorld::new();
	world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));

	let floor = add_static_box(&mut world, Vec3::new(0.0, -0.5, 0.0), Vec3::new(20.0, 0.5, 20.0));
	world.body_mut(floor).unwrap().set_material(0.5, 0.0).unwrap();

	let bouncy = add_dynamic_sphere(&mut world, Vec3::new(-2.0, 2.0, 0.0), 0.5, 1.0);
	{
		let mut m = world.body_mut(bouncy).unwrap();
		m.set_material(0.2, 0.85).unwrap();
		m.set_damping(0.0, 0.0).unwrap();
	}

	let dead = add_dynamic_sphere(&mut world, Vec3::new(2.0, 2.0, 0.0), 0.5, 1.0);
	{
		let mut m = world.body_mut(dead).unwrap();
		m.set_material(0.2, 0.0).unwrap();
		m.set_damping(0.0, 0.0).unwrap();
	}

	let mut bouncy_peak_after_bounce = 0.0_f32;
	let mut hit_floor = false;
	for _ in 0..90 {
		world.step(DT);
		let view = world.body(bouncy).unwrap();
		if view.motion.linear_velocity.y > 1.0 {
			hit_floor = true;
		}
		if hit_floor {
			bouncy_peak_after_bounce = bouncy_peak_after_bounce.max(view.pose.position.y);
		}
	}

	assert!(hit_floor, "bouncy sphere must rebound upward");
	assert!(
		bouncy_peak_after_bounce > 1.0,
		"bouncy sphere peak {bouncy_peak_after_bounce} should exceed resting height"
	);
	let dead_y = world.body(dead).unwrap().pose.position.y;
	assert!(
		(dead_y - 0.5).abs() < 0.1,
		"zero-restitution sphere should settle on floor, got y={dead_y}"
	);
}

#[test]
fn lock_axis_2d_prevents_out_of_plane_motion_and_tilt() {
	let mut world = PhysicsWorld::new();
	let b = add_dynamic_box(&mut world, Vec3::ZERO, Vec3::splat(0.5), 1.0);
	{
		let mut m = world.body_mut(b).unwrap();
		m.set_locked_axes(LockAxis::LOCK_2D);
		m.apply_linear_impulse(Vec3::new(3.0, 2.0, 10.0)).unwrap();
		m.apply_angular_impulse(Vec3::new(5.0, 5.0, 2.0)).unwrap();
	}

	for _ in 0..10 {
		world.step(DT);
	}

	let view = world.body(b).unwrap();
	assert!(view.pose.position.z.abs() < 1e-6 && view.motion.linear_velocity.z.abs() < 1e-6);
	assert!(view.motion.angular_velocity.x.abs() < 1e-6 && view.motion.angular_velocity.y.abs() < 1e-6);
	assert!(view.pose.position.x > 0.1 && view.pose.position.y > 0.1);
}

#[test]
fn linkage_parent_child_hierarchy_propagation() {
	let mut world = PhysicsWorld::new();
	let parent = add_dynamic_box(&mut world, Vec3::ZERO, Vec3::splat(0.5), 1.0);
	let child = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(2.0, 0.0, 0.0)),
			shape: Shape::Sphere { radius: 0.25 },
			body_type: BodyType::Kinematic,
			..Default::default()
		})
		.unwrap();

	world
		.body_mut(child)
		.unwrap()
		.set_parent(Some(parent), Vec3::new(2.0, 0.0, 0.0), Quat::IDENTITY)
		.unwrap();
	world
		.body_mut(parent)
		.unwrap()
		.set_linear_velocity(Vec3::new(0.0, 6.0, 0.0))
		.unwrap();

	for _ in 0..10 {
		world.step(DT);
	}

	let p_pos = world.body(parent).unwrap().pose.position;
	let c_pos = world.body(child).unwrap().pose.position;
	assert!(p_pos.y > 0.5);
	assert!((c_pos - (p_pos + Vec3::new(2.0, 0.0, 0.0))).length() < 1e-3);
}

#[test]
fn sleeping_and_wake_on_destroy() {
	let mut world = PhysicsWorld::new();
	world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));

	let floor = add_static_box(&mut world, Vec3::new(0.0, -0.5, 0.0), Vec3::new(10.0, 0.5, 10.0));
	let bottom = add_dynamic_box(&mut world, Vec3::new(0.0, 0.5, 0.0), Vec3::splat(0.5), 1.0);
	let top = add_dynamic_box(&mut world, Vec3::new(0.0, 1.5, 0.0), Vec3::splat(0.5), 1.0);

	for _ in 0..120 {
		world.step(DT);
	}
	assert!(world.is_body_alive(floor));
	assert!(world.body(bottom).unwrap().is_sleeping());
	assert!(world.body(top).unwrap().is_sleeping());

	world.destroy_body(bottom).expect("destroy bottom");
	assert!(!world.body(top).unwrap().is_sleeping());

	for _ in 0..30 {
		world.step(DT);
	}
	assert!(world.body(top).unwrap().pose.position.y < 1.2);
}

#[test]
fn joints_all_kinds_motors_limits_and_breakage() {
	let mut world = PhysicsWorld::new();
	world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));

	// Distance pendulum
	let anchor = add_static_box(&mut world, Vec3::new(0.0, 5.0, 0.0), Vec3::splat(0.3));
	let bob = add_dynamic_sphere(&mut world, Vec3::new(2.0, 5.0, 0.0), 0.3, 1.0);
	let dist_jh = world.create_joint(JointDesc::distance(anchor, bob, 2.0)).unwrap();
	assert!(!world.joint(dist_jh).unwrap().common.is_broken);

	// Revolute with limits + motor
	let rev_base = add_static_box(&mut world, Vec3::new(10.0, 5.0, 0.0), Vec3::splat(0.4));
	let rotor = add_dynamic_box(&mut world, Vec3::new(11.0, 5.0, 0.0), Vec3::new(0.5, 0.2, 0.2), 1.0);
	world.body_mut(rotor).unwrap().set_damping(0.0, 0.0).unwrap();
	let rev_jh = world
		.create_joint(
			JointDesc::revolute(rev_base, rotor, Vec3::Z, Vec3::Z)
				.with_anchors(Vec3::ZERO, Vec3::new(-1.0, 0.0, 0.0))
				.with_collide_connected(false)
				.with_motor(4.0, 50.0)
				.with_limits(-0.5, 0.5),
		)
		.unwrap();
	assert!(world.joint(rev_jh).is_ok());

	// Prismatic slider
	let rail = add_static_box(&mut world, Vec3::new(-10.0, 5.0, 0.0), Vec3::splat(0.4));
	let slider = add_dynamic_box(&mut world, Vec3::new(-10.0, 5.0, 0.0), Vec3::splat(0.3), 1.0);
	world.body_mut(slider).unwrap().set_damping(0.0, 0.0).unwrap();
	world
		.create_joint(
			JointDesc::prismatic(rail, slider, Vec3::X)
				.with_collide_connected(false)
				.with_motor(5.0, 40.0)
				.with_limits(-0.5, 1.0),
		)
		.unwrap();

	// Spring + ConeTwist
	let ceiling = add_static_box(&mut world, Vec3::new(20.0, 6.0, 0.0), Vec3::splat(0.3));
	let spring_bob = add_dynamic_sphere(&mut world, Vec3::new(20.0, 3.0, 0.0), 0.3, 1.0);
	let spring_jh = world
		.create_joint(JointDesc::spring(ceiling, spring_bob, 2.0, 10.0, 1.0))
		.unwrap();
	world
		.joint_mut(spring_jh)
		.unwrap()
		.set_spring_frequency_and_damping(2.5, 0.5, 1.0)
		.unwrap();

	let ct_base = add_static_box(&mut world, Vec3::new(26.0, 6.0, 0.0), Vec3::splat(0.3));
	let ct_arm = add_dynamic_box(&mut world, Vec3::new(26.0, 4.5, 0.0), Vec3::new(0.2, 0.5, 0.2), 1.0);
	world
		.create_joint(
			JointDesc::cone_twist(ct_base, ct_arm, Vec3::Y, Vec3::Y)
				.with_anchors(Vec3::new(0.0, -0.5, 0.0), Vec3::new(0.0, 1.0, 0.0))
				.with_swing_limit(0.5)
				.with_twist_limits(-0.3, 0.3),
		)
		.unwrap();
	world
		.body_mut(ct_arm)
		.unwrap()
		.apply_linear_impulse(Vec3::new(3.0, 0.0, 0.0))
		.unwrap();

	// Breakable ball-socket under load
	let br_base = add_static_box(&mut world, Vec3::new(-20.0, 5.0, 0.0), Vec3::splat(0.3));
	let br_box = add_dynamic_box(&mut world, Vec3::new(-18.0, 5.0, 0.0), Vec3::splat(0.4), 2.0);
	let br_jh = world
		.create_joint(
			JointDesc::ball_socket(br_base, br_box)
				.with_anchors(Vec3::X, Vec3::NEG_X)
				.with_break_impulse(1.0)
				.with_break_force(30.0, 30.0),
		)
		.unwrap();
	world
		.body_mut(br_box)
		.unwrap()
		.apply_linear_impulse(Vec3::new(30.0, 0.0, 0.0))
		.unwrap();

	let mut saw_break = false;
	for _ in 0..90 {
		world.step(DT);
		for ev in world.last_joint_break_events() {
			if ev.joint == br_jh {
				saw_break = true;
			}
		}
	}

	let dist = (world.body(bob).unwrap().pose.position - world.body(anchor).unwrap().pose.position).length();
	assert!((dist - 2.0).abs() < 0.15, "distance joint drifted: dist={dist}");

	let (_axis, angle) = world.body(rotor).unwrap().pose.orientation.to_axis_angle();
	assert!(angle <= 0.65 && angle > 0.1, "revolute rotor angle={angle}");

	let slider_dx = world.body(slider).unwrap().pose.position.x + 10.0;
	assert!(slider_dx > 0.5 && slider_dx <= 1.15, "slider dx={slider_dx}");

	assert!(world.body(spring_bob).unwrap().pose.position.y > 2.5);
	assert!(world.body(ct_arm).unwrap().pose.position.y > 3.5);
	assert!(saw_break && world.joint(br_jh).unwrap().common.is_broken);
}

#[test]
fn spatial_queries_triggers_and_collision_events() {
	let mut world = PhysicsWorld::new();
	let near = add_static_box(&mut world, Vec3::new(0.0, 0.0, -5.0), Vec3::splat(0.5));
	let far = add_static_box(&mut world, Vec3::new(0.0, 0.0, -10.0), Vec3::splat(0.5));

	let hit = world
		.raycast(Vec3::ZERO, Vec3::new(0.0, 0.0, -1.0), 50.0, u32::MAX)
		.expect("raycast near");
	assert_eq!(hit.body, Some(near));
	assert!((hit.distance - 4.5).abs() < 1e-3);

	let all = world.raycast_all(Vec3::ZERO, Vec3::new(0.0, 0.0, -1.0), 50.0, u32::MAX);
	assert_eq!(all.len(), 2);
	assert_eq!(all[0].body, Some(near));
	assert_eq!(all[1].body, Some(far));

	assert_eq!(
		world.overlap_sphere(Vec3::new(0.0, 0.0, -5.0), 0.75, u32::MAX),
		vec![near]
	);
	assert_eq!(
		world.overlap_box(Vec3::new(0.0, 0.0, -5.0), Vec3::splat(0.75), Quat::IDENTITY, u32::MAX),
		vec![near]
	);
	assert_eq!(
		world
			.sweep_sphere(Vec3::ZERO, 0.5, Vec3::new(0.0, 0.0, -1.0), 10.0, u32::MAX)
			.unwrap()
			.body,
		Some(near)
	);
	assert_eq!(
		world
			.sweep_box(
				Vec3::ZERO,
				Vec3::splat(0.5),
				Quat::IDENTITY,
				Vec3::new(0.0, 0.0, -1.0),
				10.0,
				u32::MAX,
			)
			.unwrap()
			.body,
		Some(near)
	);
	assert_eq!(
		world
			.sweep_capsule(
				Vec3::ZERO,
				0.5,
				0.5,
				Quat::IDENTITY,
				Vec3::new(0.0, 0.0, -1.0),
				10.0,
				u32::MAX,
			)
			.unwrap()
			.body,
		Some(near)
	);

	// Filtered layers
	let a = add_dynamic_sphere(&mut world, Vec3::new(10.0, 0.0, 0.0), 0.5, 1.0);
	let sensor = add_static_box(&mut world, Vec3::new(12.0, 0.0, 0.0), Vec3::splat(0.5));
	{
		let mut m = world.body_mut(a).unwrap();
		m.set_filter(CollisionFilter {
			layer: 0b0010,
			mask: 0b0010,
		});
		m.set_damping(0.0, 0.0).unwrap();
		m.set_linear_velocity(Vec3::new(6.0, 0.0, 0.0)).unwrap();
	}
	{
		let mut m = world.body_mut(sensor).unwrap();
		m.set_filter(CollisionFilter {
			layer: 0b0010,
			mask: 0b0010,
		});
		m.set_trigger(true);
	}

	let mut saw_trigger_enter = false;
	let mut saw_trigger_exit = false;
	for _ in 0..45 {
		world.step(DT);
		for ev in world.last_collision_events() {
			match ev {
				CollisionEvent::TriggerEnter { body_a, body_b }
					if (*body_a == a && *body_b == sensor) || (*body_a == sensor && *body_b == a) =>
				{
					saw_trigger_enter = true;
				}
				CollisionEvent::TriggerExit { body_a, body_b }
					if (*body_a == a && *body_b == sensor) || (*body_a == sensor && *body_b == a) =>
				{
					saw_trigger_exit = true;
				}
				_ => {}
			}
		}
	}
	assert!(saw_trigger_enter && saw_trigger_exit);
	assert!(world.body(a).unwrap().pose.position.x > 13.0);

	// DynamicBvh and NarrowPhase directly exported under collision::*
	let mut bvh: DynamicBvh<u32> = DynamicBvh::new();
	bvh.insert_leaf(1, &Aabb::new(Vec3::splat(-1.0), Vec3::splat(1.0)));
	let mut bvh_hits = Vec::new();
	bvh.query_aabb(&Aabb::new(Vec3::splat(-0.5), Vec3::splat(0.5)), |id| bvh_hits.push(id));
	assert_eq!(bvh_hits, vec![1]);

	let info: CollisionInfo = NarrowPhase::test_sphere_sphere(
		1.0,
		&Pose::IDENTITY,
		1.0,
		&Pose::from_position(Vec3::new(1.5, 0.0, 0.0)),
	)
	.expect("overlapping spheres");
	assert!(info.has_collision);
	assert!((info.penetration - 0.5).abs() < 1e-4);
}

#[test]
fn broadphase_solver_and_determinism_baseline() {
	let run = |threads: usize| {
		let mut w = world_with_threads(threads);
		w.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
		add_static_box(&mut w, Vec3::new(0.0, -0.5, 0.0), Vec3::new(20.0, 0.5, 20.0));
		for y in 0..4 {
			for x in 0..4 {
				add_dynamic_box(
					&mut w,
					Vec3::new((x as f32 - 1.5) * 1.05, (y as f32).mul_add(1.1, 0.6), 0.0),
					Vec3::splat(0.5),
					1.0,
				);
			}
		}
		let summary = measure_profile_summary(&mut w, 2, 43, DT);
		assert!(summary.max_broadphase_pairs >= 4);
		assert!(summary.max_contact_count >= 1);
		w
	};

	let w1 = run(1);
	let w4 = run(4);
	assert_worlds_bit_identical(&w1, &w4);
}
