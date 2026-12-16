// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

//! Integration tests for [`KinematicCharacterController`].

use baryon_collision::{HeightfieldData, Shape, StaticMeshData};
use baryon_core::BodyType;
use baryon_dynamics::{
	BodyDesc, CharacterControllerConfig, KinematicCharacterController, PhysicsWorld, QueryFilter,
};
use baryon_math::{Pose, Quat, Vec3};
use core::f32::consts::PI;
use std::sync::Arc;

fn standing_capsule() -> Shape {
	Shape::Capsule {
		radius: 0.35,
		height: 1.0,
	}
}

fn crouched_capsule() -> Shape {
	Shape::Capsule {
		radius: 0.35,
		height: 0.3,
	}
}

fn spawn_static_box(world: &mut PhysicsWorld, pos: Vec3, half_extents: Vec3, orientation: Quat) -> baryon_core::BodyHandle {
	world
		.create_body(BodyDesc {
			pose: Pose::new(pos, orientation),
			shape: Shape::Box { half_extents },
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap()
}

fn spawn_kinematic_capsule(world: &mut PhysicsWorld, pos: Vec3, shape: Shape) -> baryon_core::BodyHandle {
	world
		.create_body(BodyDesc {
			pose: Pose::from_position(pos),
			shape,
			body_type: BodyType::Kinematic,
			..Default::default()
		})
		.unwrap()
}

#[test]
fn flat_ground_walking_and_gravity_landing() {
	let mut world = PhysicsWorld::new();
	spawn_static_box(&mut world, Vec3::new(0.0, -0.5, 0.0), Vec3::new(30.0, 0.5, 30.0), Quat::IDENTITY);

	let body = spawn_kinematic_capsule(&mut world, Vec3::new(0.0, 2.5, 0.0), standing_capsule());
	let mut kcc = KinematicCharacterController::from_body(&world, body, CharacterControllerConfig::default()).unwrap();
	let mut virt = KinematicCharacterController::virtual_character(
		standing_capsule(),
		Pose::from_position(Vec3::new(0.0, 2.5, 4.0)),
		CharacterControllerConfig::default(),
	)
	.unwrap();

	let dt = 1.0 / 60.0;
	let mut vy_body = 0.0_f32;
	let mut vy_virt = 0.0_f32;

	// Fall onto flat ground.
	for _ in 0..90 {
		vy_body = if kcc.is_grounded() {
			-2.0
		} else {
			(vy_body - 20.0 * dt).max(-20.0)
		};
		vy_virt = if virt.is_grounded() {
			-2.0
		} else {
			(vy_virt - 20.0 * dt).max(-20.0)
		};
		kcc.move_character(&mut world, Vec3::new(0.0, vy_body * dt, 0.0), dt);
		virt.move_character(&mut world, Vec3::new(0.0, vy_virt * dt, 0.0), dt);
		world.step(dt);
	}

	assert!(kcc.is_grounded(), "body-backed controller should land on ground");
	assert!(virt.is_grounded(), "virtual controller should land on ground");
	assert!(
		(kcc.position().y - 0.865).abs() < 0.03,
		"expected standing height ~0.865, got {}",
		kcc.position().y
	);
	assert_eq!(world.body(body).unwrap().motion.linear_velocity, Vec3::ZERO);

	// Walk +X smoothly across flat floor; kinematic body must not double-integrate.
	let start_x = kcc.position().x;
	for _ in 0..60 {
		let res = kcc.move_character(&mut world, Vec3::new(5.0 * dt, -2.0 * dt, 0.0), dt);
		let vres = virt.move_character(&mut world, Vec3::new(5.0 * dt, -2.0 * dt, 0.0), dt);
		assert!(res.ground.grounded);
		assert!(vres.ground.grounded);
		assert!(!res.hit_wall);
		world.step(dt);
		assert_eq!(world.body(body).unwrap().motion.linear_velocity, Vec3::ZERO);
	}

	let dx = kcc.position().x - start_x;
	assert!((dx - 5.0).abs() < 0.08, "expected ~5.0m walk distance, got {dx}");
	assert!((kcc.position().y - 0.865).abs() < 0.03);
	assert!((virt.position().x - start_x - 5.0).abs() < 0.08);
}

#[test]
fn wall_and_v_corner_sliding_without_snagging_or_tunneling() {
	let mut world = PhysicsWorld::new();
	spawn_static_box(&mut world, Vec3::new(0.0, -0.5, 0.0), Vec3::new(30.0, 0.5, 30.0), Quat::IDENTITY);

	// Oblique slide along a single axis-aligned wall (x >= 2.0).
	spawn_static_box(&mut world, Vec3::new(2.5, 2.0, 0.0), Vec3::new(0.5, 2.0, 12.0), Quat::IDENTITY);

	let body = spawn_kinematic_capsule(&mut world, Vec3::new(0.8, 0.865, 0.0), standing_capsule());
	let mut kcc = KinematicCharacterController::from_body(&world, body, CharacterControllerConfig::default()).unwrap();
	let dt = 1.0 / 60.0;

	for _ in 0..60 {
		let res = kcc.move_character(&mut world, Vec3::new(4.0 * dt, -2.0 * dt, 3.0 * dt), dt);
		assert!(res.pose.position.x <= 1.66, "tunneled into single wall: x={}", res.pose.position.x);
	}
	assert!(kcc.position().z > 2.5, "failed to slide along wall: z={}", kcc.position().z);

	// Converging V-corner formed by two walls narrowing along +Z toward an apex near z = 10.
	let mut corner_world = PhysicsWorld::new();
	spawn_static_box(
		&mut corner_world,
		Vec3::new(0.0, -0.5, 0.0),
		Vec3::new(30.0, 0.5, 30.0),
		Quat::IDENTITY,
	);
	let angle = 25.0_f32.to_radians();
	spawn_static_box(
		&mut corner_world,
		Vec3::new(-2.4, 2.0, 5.0),
		Vec3::new(0.4, 2.0, 6.0),
		Quat::from_rotation_y(angle),
	);
	spawn_static_box(
		&mut corner_world,
		Vec3::new(2.4, 2.0, 5.0),
		Vec3::new(0.4, 2.0, 6.0),
		Quat::from_rotation_y(-angle),
	);

	let cb = spawn_kinematic_capsule(&mut corner_world, Vec3::new(0.2, 0.865, 2.0), standing_capsule());
	let mut ckcc =
		KinematicCharacterController::from_body(&corner_world, cb, CharacterControllerConfig::default()).unwrap();

	let mut last_disp = Vec3::ZERO;
	for _ in 0..120 {
		let res = ckcc.move_character(&mut corner_world, Vec3::new(0.0, -2.0 * dt, 5.0 * dt), dt);
		assert!(res.pose.is_finite());
		last_disp = res.effective_displacement;
	}
	assert!(
		last_disp.length() < 1e-3,
		"expected clean stop inside V-corner without jitter, got {last_disp:?}"
	);
	assert!(
		ckcc.position().z > 5.0 && ckcc.position().z < 9.5,
		"expected character wedged near V-corner apex without tunneling: z={}",
		ckcc.position().z
	);
	let overlaps = corner_world.overlap_shape_filtered(
		ckcc.shape(),
		&ckcc.pose(),
		QueryFilter::solid_only().with_exclude_body(cb),
	);
	assert!(overlaps.is_empty(), "character left overlapping V-corner: {overlaps:?}");
}

#[test]
fn walkable_ramp_vs_steep_slope_rejection() {
	let mut world = PhysicsWorld::new();
	spawn_static_box(&mut world, Vec3::new(0.0, -0.5, 0.0), Vec3::new(40.0, 0.5, 40.0), Quat::IDENTITY);

	// 30 deg walkable ramp rising in +X starting around x = 1.0.
	let ramp_angle = 30.0_f32.to_radians();
	spawn_static_box(
		&mut world,
		Vec3::new(5.0, 2.0, 0.0),
		Vec3::new(5.0, 0.25, 2.0),
		Quat::from_rotation_z(ramp_angle),
	);

	// 60 deg steep slope at z = 8.0 rising steeply in +X.
	let steep_angle = 60.0_f32.to_radians();
	spawn_static_box(
		&mut world,
		Vec3::new(4.0, 2.5, 8.0),
		Vec3::new(4.0, 0.25, 2.0),
		Quat::from_rotation_z(steep_angle),
	);

	let dt = 1.0 / 60.0;
	let body = spawn_kinematic_capsule(&mut world, Vec3::new(-0.5, 0.865, 0.0), standing_capsule());
	let mut kcc = KinematicCharacterController::from_body(&world, body, CharacterControllerConfig::default()).unwrap();

	// Walk up 30 deg ramp.
	for _ in 0..90 {
		let res = kcc.move_character(&mut world, Vec3::new(4.5 * dt, -2.0 * dt, 0.0), dt);
		assert!(res.pose.is_finite());
	}
	assert!(kcc.is_grounded(), "character should stay grounded on 30 deg ramp");
	assert!(
		kcc.position().y > 1.8,
		"character should climb 30 deg ramp, y={}",
		kcc.position().y
	);

	// Stand still on the 30 deg ramp under gravity: must not creep downhill.
	let hold_pose = kcc.pose();
	for _ in 0..60 {
		let res = kcc.move_character(&mut world, Vec3::new(0.0, -9.81 * dt, 0.0), dt);
		assert!(res.ground.grounded);
	}
	assert!(
		(kcc.position() - hold_pose.position).length() < 1e-3,
		"character crept on walkable ramp: before={:?} after={:?}",
		hold_pose.position,
		kcc.position()
	);

	// Walk into 60 deg steep slope: must reject climbing.
	kcc.set_pose(&mut world, Pose::from_position(Vec3::new(1.2, 0.865, 8.0)))
		.unwrap();
	let mut saw_wall = false;
	for _ in 0..60 {
		let res = kcc.move_character(&mut world, Vec3::new(4.0 * dt, -2.0 * dt, 0.0), dt);
		saw_wall |= res.hit_wall;
	}
	assert!(saw_wall, "steep 60 deg slope should report hit_wall");
	assert!(
		kcc.position().y < 0.95,
		"character should not climb 60 deg steep slope, y={}",
		kcc.position().y
	);

	// Dropping onto 60 deg slope should slide down with grounded == false, on_steep_slope == true.
	kcc.set_pose(&mut world, Pose::from_position(Vec3::new(3.5, 4.0, 8.0)))
		.unwrap();
	let mut saw_steep = false;
	let mut start_drop_x = None;
	for _ in 0..45 {
		let res = kcc.move_character(&mut world, Vec3::new(0.0, -8.0 * dt, 0.0), dt);
		if res.ground.on_steep_slope {
			saw_steep = true;
			assert!(!res.ground.grounded, "60 deg slope must not count as walkable ground");
			start_drop_x.get_or_insert(res.pose.position.x);
		}
	}
	assert!(saw_steep, "falling onto 60 deg slope should report on_steep_slope");
	assert!(
		kcc.position().x < start_drop_x.unwrap(),
		"should slide downhill (-X) on 60 deg slope"
	);
}

#[test]
fn staircase_climbing_and_high_wall_rejection() {
	let mut world = PhysicsWorld::new();
	spawn_static_box(&mut world, Vec3::new(0.0, -0.5, 0.0), Vec3::new(30.0, 0.5, 30.0), Quat::IDENTITY);

	// 5-step staircase (step_h = 0.22 <= 0.35, step_d = 0.45 >= 0.10).
	let step_h = 0.22_f32;
	let step_d = 0.45_f32;
	for i in 0..5 {
		let top_y = (i + 1) as f32 * step_h;
		let cx = 1.0 + i as f32 * step_d + step_d * 0.5;
		spawn_static_box(
			&mut world,
			Vec3::new(cx, top_y * 0.5, 0.0),
			Vec3::new(step_d * 0.5, top_y * 0.5, 2.0),
			Quat::IDENTITY,
		);
	}
	// Wide top landing extending past step 5.
	spawn_static_box(
		&mut world,
		Vec3::new(1.0 + 5.0 * step_d + 1.5, 5.0 * step_h * 0.5, 0.0),
		Vec3::new(1.5, 5.0 * step_h * 0.5, 2.0),
		Quat::IDENTITY,
	);

	// Tall wall at z = 6.0 (height = 0.90 > max_step_height).
	spawn_static_box(&mut world, Vec3::new(1.5, 0.45, 6.0), Vec3::new(0.5, 0.45, 1.5), Quat::IDENTITY);

	// Narrow ledge (depth = 0.05 < min_step_depth = 0.10) right in front of a tall wall at z = -6.0.
	spawn_static_box(
		&mut world,
		Vec3::new(1.025, 0.11, -6.0),
		Vec3::new(0.025, 0.11, 1.5),
		Quat::IDENTITY,
	);
	spawn_static_box(
		&mut world,
		Vec3::new(1.55, 0.75, -6.0),
		Vec3::new(0.5, 0.75, 1.5),
		Quat::IDENTITY,
	);

	let dt = 1.0 / 60.0;
	let body = spawn_kinematic_capsule(&mut world, Vec3::new(0.0, 0.865, 0.0), standing_capsule());
	let mut kcc = KinematicCharacterController::from_body(&world, body, CharacterControllerConfig::default()).unwrap();
	// Settle onto ground.
	kcc.move_character(&mut world, Vec3::new(0.0, -2.0 * dt, 0.0), dt);
	assert!(kcc.is_grounded());

	let mut stepped_count = 0usize;
	for _ in 0..60 {
		let res = kcc.move_character(&mut world, Vec3::new(4.5 * dt, -2.0 * dt, 0.0), dt);
		if res.stepped_up {
			stepped_count += 1;
		}
	}
	assert!(stepped_count >= 5, "expected multiple step-ups climbing 5 stairs, got {stepped_count}");
	assert!(
		kcc.position().y >= 5.0 * step_h + 0.85 - 0.03,
		"expected character on top landing (~1.965), got {}",
		kcc.position().y
	);
	assert!(kcc.is_grounded());

	// High wall rejection.
	kcc.set_pose(&mut world, Pose::from_position(Vec3::new(0.0, 0.865, 6.0)))
		.unwrap();
	kcc.move_character(&mut world, Vec3::new(0.0, -2.0 * dt, 0.0), dt);
	for _ in 0..45 {
		let res = kcc.move_character(&mut world, Vec3::new(4.0 * dt, -2.0 * dt, 0.0), dt);
		assert!(!res.stepped_up, "should never step up onto 0.90m wall");
	}
	assert!(kcc.position().x <= 0.66, "blocked before tall wall at x=1.0: x={}", kcc.position().x);

	// Narrow ledge (< min_step_depth) rejection.
	kcc.set_pose(&mut world, Pose::from_position(Vec3::new(0.0, 0.865, -6.0)))
		.unwrap();
	kcc.move_character(&mut world, Vec3::new(0.0, -2.0 * dt, 0.0), dt);
	for _ in 0..45 {
		let res = kcc.move_character(&mut world, Vec3::new(4.0 * dt, -2.0 * dt, 0.0), dt);
		assert!(!res.stepped_up, "narrow 0.05m ledge before wall must not step up");
	}
	assert!(kcc.position().y < 0.90);
}

#[test]
fn downhill_ground_snapping_and_dropoff() {
	let mut world = PhysicsWorld::new();
	// Top platform top y = 3.0 for x <= 1.0, connected smoothly to a 25 deg downward ramp for x > 1.0.
	spawn_static_box(&mut world, Vec3::new(-1.0, 2.5, 0.0), Vec3::new(2.0, 0.5, 2.5), Quat::IDENTITY);
	let down_angle = -25.0_f32.to_radians();
	let ramp_half_len = 5.0_f32;
	let ramp_thick = 0.25_f32;
	let rot = Quat::from_rotation_z(down_angle);
	let local_top_left = Vec3::new(-ramp_half_len, ramp_thick, 0.0);
	let center = Vec3::new(1.0, 3.0, 0.0) - (rot * local_top_left);
	spawn_static_box(&mut world, center, Vec3::new(ramp_half_len, ramp_thick, 2.5), rot);

	let dt = 1.0 / 60.0;
	let body = spawn_kinematic_capsule(&mut world, Vec3::new(0.2, 3.865, 0.0), standing_capsule());
	let mut kcc = KinematicCharacterController::from_body(&world, body, CharacterControllerConfig::default()).unwrap();
	kcc.move_character(&mut world, Vec3::new(0.0, -2.0 * dt, 0.0), dt);
	assert!(kcc.is_grounded());

	// Walk purely horizontally (+X); ground snapping must keep the character glued to the 25 deg downhill ramp.
	let mut snapped_frames = 0usize;
	for i in 0..60 {
		let res = kcc.move_character(&mut world, Vec3::new(4.5 * dt, 0.0, 0.0), dt);
		assert!(res.ground.grounded, "lost ground contact on downhill frame {i}");
		if res.snapped_to_ground {
			snapped_frames += 1;
		}
	}
	assert!(snapped_frames >= 25, "expected frequent downhill ground snapping, got {snapped_frames}");
	assert!(kcc.position().y < 2.6, "expected downhill descent, got y={}", kcc.position().y);

	// Cliff drop-off beyond snap_to_ground_distance.
	let mut cliff_world = PhysicsWorld::new();
	spawn_static_box(&mut cliff_world, Vec3::new(0.0, -0.5, 0.0), Vec3::new(20.0, 0.5, 20.0), Quat::IDENTITY);
	spawn_static_box(&mut cliff_world, Vec3::new(0.0, 2.5, 0.0), Vec3::new(1.5, 0.5, 2.0), Quat::IDENTITY);

	let cb = spawn_kinematic_capsule(&mut cliff_world, Vec3::new(1.0, 3.865, 0.0), standing_capsule());
	let mut ckcc =
		KinematicCharacterController::from_body(&cliff_world, cb, CharacterControllerConfig::default()).unwrap();
	ckcc.move_character(&mut cliff_world, Vec3::new(0.0, -2.0 * dt, 0.0), dt);
	assert!(ckcc.is_grounded());

	for _ in 0..20 {
		ckcc.move_character(&mut cliff_world, Vec3::new(4.5 * dt, 0.0, 0.0), dt);
	}
	assert!(
		!ckcc.is_grounded(),
		"walking off 3.0m cliff must clear grounded state, y={}",
		ckcc.position().y
	);
}

#[test]
fn moving_and_rotating_kinematic_platform_carry() {
	let mut world = PhysicsWorld::new();
	let platform = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 0.5, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::new(3.0, 0.25, 3.0),
			},
			body_type: BodyType::Kinematic,
			..Default::default()
		})
		.unwrap();

	let body = spawn_kinematic_capsule(&mut world, Vec3::new(1.4, 1.615, 0.6), standing_capsule());
	let mut kcc = KinematicCharacterController::from_body(&world, body, CharacterControllerConfig::default()).unwrap();
	let dt = 1.0 / 60.0;

	// Initial settle onto platform.
	kcc.move_character(&mut world, Vec3::new(0.0, -2.0 * dt, 0.0), dt);
	assert_eq!(kcc.ground_state().ground_body, Some(platform));

	// Part A: Linear translating kinematic platform (including upward & horizontal motion).
	let initial_local = world.body(platform).unwrap().pose.inverse_transform_point(kcc.position());
	for step in 1..=40 {
		let p_pos = Vec3::new(0.05 * step as f32, 0.5 + 0.015 * step as f32, -0.03 * step as f32);
		world.body_mut(platform).unwrap().set_pose(Pose::from_position(p_pos)).unwrap();
		let res = kcc.move_character(&mut world, Vec3::new(0.0, -0.5 * dt, 0.0), dt);
		assert!(res.ground.grounded);
		assert_eq!(res.ground.ground_body, Some(platform));
		world.step(dt);
	}
	let final_local = world.body(platform).unwrap().pose.inverse_transform_point(kcc.position());
	assert!(
		(final_local - initial_local).length() < 1e-2,
		"linear platform carry drifted: init={initial_local:?} final={final_local:?}"
	);

	// Part B: Rotating turntable kinematic platform with off-center character.
	let local_before_rot = world.body(platform).unwrap().pose.inverse_transform_point(kcc.position());
	let start_yaw = 0.0_f32;
	let d_yaw = 0.03_f32;
	let p_origin = world.body(platform).unwrap().pose.position;
	for step in 1..=40 {
		let rot = Quat::from_rotation_y(d_yaw * step as f32);
		world
			.body_mut(platform)
			.unwrap()
			.set_pose(Pose::new(p_origin, rot))
			.unwrap();
		let res = kcc.move_character(&mut world, Vec3::new(0.0, -0.5 * dt, 0.0), dt);
		assert!(res.ground.grounded);
		assert_eq!(res.ground.ground_body, Some(platform));
		world.step(dt);
	}
	let local_after_rot = world.body(platform).unwrap().pose.inverse_transform_point(kcc.position());
	assert!(
		(local_after_rot - local_before_rot).length() < 1e-2,
		"rotating platform carry drifted: before={local_before_rot:?} after={local_after_rot:?}"
	);
	let expected_fwd = Quat::from_rotation_y(start_yaw + 40.0 * d_yaw) * Vec3::X;
	let actual_fwd = kcc.orientation() * Vec3::X;
	assert!(
		actual_fwd.dot(expected_fwd) > 0.99,
		"character yaw did not rotate with turntable: actual={actual_fwd:?} expected={expected_fwd:?}"
	);
}

#[test]
fn pushing_dynamic_bodies_without_launching() {
	let mut world = PhysicsWorld::new();
	world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
	spawn_static_box(&mut world, Vec3::new(0.0, -0.5, 0.0), Vec3::new(30.0, 0.5, 30.0), Quat::IDENTITY);

	let crate_body = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(2.0, 0.4, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.4),
			},
			body_type: BodyType::Dynamic,
			mass: 15.0,
			friction: 0.4,
			..Default::default()
		})
		.unwrap();

	let body = spawn_kinematic_capsule(&mut world, Vec3::new(0.6, 0.865, 0.0), standing_capsule());
	let mut kcc = KinematicCharacterController::from_body(&world, body, CharacterControllerConfig::default()).unwrap();

	let dt = 1.0 / 60.0;
	let walk_speed = 4.0_f32;
	let mut max_crate_speed = 0.0_f32;

	for _ in 0..60 {
		kcc.move_character(&mut world, Vec3::new(walk_speed * dt, -2.0 * dt, 0.0), dt);
		world.step(dt);
		let spd = world.body(crate_body).unwrap().motion.linear_velocity.length();
		max_crate_speed = max_crate_speed.max(spd);
	}

	let final_crate_x = world.body(crate_body).unwrap().pose.position.x;
	assert!(
		final_crate_x > 2.5,
		"dynamic crate should be pushed >0.5m along +X, got x={final_crate_x}"
	);
	assert!(
		max_crate_speed <= walk_speed * 1.5,
		"dynamic crate was launched too fast: max_speed={max_crate_speed} (walk_speed={walk_speed})"
	);
}

#[test]
fn crouch_uncrouch_ceiling_clearance_blocking() {
	let mut world = PhysicsWorld::new();
	world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
	spawn_static_box(&mut world, Vec3::new(0.0, -0.5, 0.0), Vec3::new(30.0, 0.5, 30.0), Quat::IDENTITY);

	// Overhead ceiling beam covering x in [1.0, 4.0] with bottom clearance at y = 1.25.
	spawn_static_box(&mut world, Vec3::new(2.5, 2.0, 0.0), Vec3::new(1.5, 0.75, 2.0), Quat::IDENTITY);

	let body = spawn_kinematic_capsule(&mut world, Vec3::new(0.0, 0.865, 0.0), standing_capsule());
	let mut kcc = KinematicCharacterController::from_body(&world, body, CharacterControllerConfig::default()).unwrap();
	let dt = 1.0 / 60.0;
	kcc.move_character(&mut world, Vec3::new(0.0, -2.0 * dt, 0.0), dt);

	// Crouch before entering low tunnel.
	assert!(kcc.try_set_shape(&mut world, crouched_capsule()).unwrap());
	assert_eq!(*kcc.shape(), crouched_capsule());
	assert!(
		(kcc.position().y - 0.515).abs() < 0.03,
		"crouching should keep feet planted, y={}",
		kcc.position().y
	);

	// Walk under ceiling beam (x ~ 2.5).
	for _ in 0..40 {
		let res = kcc.move_character(&mut world, Vec3::new(4.0 * dt, -2.0 * dt, 0.0), dt);
		assert!(!res.hit_wall, "crouched capsule should clear 1.25m ceiling");
	}
	assert!(kcc.position().x > 2.2);

	// Uncrouch must be blocked under the beam.
	assert!(!kcc.try_set_shape(&mut world, standing_capsule()).unwrap());
	assert_eq!(*kcc.shape(), crouched_capsule());

	// Walk past the beam (x > 4.6) and uncrouch cleanly.
	for _ in 0..40 {
		kcc.move_character(&mut world, Vec3::new(4.0 * dt, -2.0 * dt, 0.0), dt);
	}
	assert!(kcc.position().x > 4.6);
	assert!(kcc.try_set_shape(&mut world, standing_capsule()).unwrap());
	assert_eq!(*kcc.shape(), standing_capsule());
	assert_eq!(world.body(body).unwrap().collider.shape, standing_capsule());

	// Verify BodyMut::set_shape updates BVH bounds and wakes sleeping neighbors.
	let probe = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 0.5, 10.0)),
			shape: Shape::Sphere { radius: 0.2 },
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();
	let sleeper = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(1.5, 0.5, 10.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.5),
			},
			body_type: BodyType::Dynamic,
			..Default::default()
		})
		.unwrap();
	for _ in 0..120 {
		world.step(dt);
	}
	assert!(world.body(sleeper).unwrap().is_sleeping(), "resting dynamic box should sleep");

	world.body_mut(probe).unwrap().set_shape(Shape::Sphere { radius: 1.1 });
	let probe_col = &world.body(probe).unwrap().collider;
	assert!(
		probe_col.local_aabb.max.y > 1.05 && probe_col.bounding_radius > 1.05,
		"set_shape must recalculate local_aabb and bounding_radius"
	);
	assert!(
		!world.body(sleeper).unwrap().is_sleeping(),
		"expanding neighbor shape should wake sleeping body"
	);
	let ray = world
		.raycast_filtered(Vec3::new(0.0, 1.3, 10.0), Vec3::NEG_Y, 2.0, QueryFilter::ALL)
		.expect("BVH bounds must reflect enlarged sphere radius 1.1");
	assert_eq!(ray.body, Some(probe));
}

#[test]
fn static_mesh_and_heightfield_internal_seam_traversal() {
	let g = 8usize;
	let mut verts = Vec::with_capacity((g + 1) * (g + 1));
	for iz in 0..=g {
		for ix in 0..=g {
			let x = (ix as f32 - g as f32 * 0.5) * 2.0;
			let z = (iz as f32 - g as f32 * 0.5) * 2.0;
			verts.push(Vec3::new(x, 0.0, z));
		}
	}
	let mut inds = Vec::with_capacity(g * g * 6);
	for iz in 0..g {
		for ix in 0..g {
			let i00 = (iz * (g + 1) + ix) as u32;
			inds.extend_from_slice(&[
				i00,
				i00 + (g + 1) as u32,
				i00 + 1,
				i00 + 1,
				i00 + (g + 1) as u32,
				i00 + (g + 2) as u32,
			]);
		}
	}

	let mut mesh_world = PhysicsWorld::new();
	mesh_world
		.create_body(BodyDesc {
			pose: Pose::IDENTITY,
			shape: Shape::StaticMesh(Arc::new(StaticMeshData::new(&verts, &inds).unwrap())),
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();

	let dt = 1.0 / 60.0;
	let m_body = spawn_kinematic_capsule(&mut mesh_world, Vec3::new(-5.0, 0.865, -2.0), standing_capsule());
	let mut m_kcc =
		KinematicCharacterController::from_body(&mesh_world, m_body, CharacterControllerConfig::default()).unwrap();
	m_kcc.move_character(&mut mesh_world, Vec3::new(0.0, -2.0 * dt, 0.0), dt);
	for _ in 0..120 {
		let res = m_kcc.move_character(&mut mesh_world, Vec3::new(4.5 * dt, -2.0 * dt, 2.0 * dt), dt);
		assert!(res.ground.grounded, "lost ground crossing StaticMesh seam");
		assert!(!res.hit_wall, "snagged on internal StaticMesh seam");
	}
	assert!(m_kcc.position().x > 3.8, "expected smooth StaticMesh traversal, x={}", m_kcc.position().x);

	// Gently undulating Heightfield (slopes well under 20 deg).
	let nx = 14usize;
	let nz = 14usize;
	let mut heights = Vec::with_capacity(nx * nz);
	for iz in 0..nz {
		for ix in 0..nx {
			let x = ix as f32;
			let z = iz as f32;
			heights.push((x * 0.35).sin() * 0.25 + (z * 0.3).cos() * 0.2);
		}
	}
	let mut hf_world = PhysicsWorld::new();
	hf_world
		.create_body(BodyDesc {
			pose: Pose::IDENTITY,
			shape: Shape::Heightfield(Arc::new(HeightfieldData::new(nx, nz, 1.5, heights, true))),
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();

	let h_body = spawn_kinematic_capsule(&mut hf_world, Vec3::new(-5.0, 2.0, -2.0), standing_capsule());
	let mut h_kcc =
		KinematicCharacterController::from_body(&hf_world, h_body, CharacterControllerConfig::default()).unwrap();
	for _ in 0..45 {
		h_kcc.move_character(&mut hf_world, Vec3::new(0.0, -8.0 * dt, 0.0), dt);
	}
	assert!(h_kcc.is_grounded());

	for _ in 0..120 {
		let res = h_kcc.move_character(&mut hf_world, Vec3::new(4.5 * dt, -2.0 * dt, 1.5 * dt), dt);
		assert!(res.ground.grounded, "lost ground crossing Heightfield seam");
		assert!(!res.hit_wall, "snagged on internal Heightfield seam");
	}
	assert!(h_kcc.position().x > 3.8, "expected smooth Heightfield traversal, x={}", h_kcc.position().x);
}

#[test]
fn kcc_deterministic_replay() {
	fn run_once() -> (Pose, bool, Pose) {
		let mut world = PhysicsWorld::new();
		world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
		spawn_static_box(&mut world, Vec3::new(0.0, -0.5, 0.0), Vec3::new(30.0, 0.5, 30.0), Quat::IDENTITY);
		spawn_static_box(&mut world, Vec3::new(2.0, 0.11, 0.0), Vec3::new(0.6, 0.11, 2.0), Quat::IDENTITY);

		let crate_body = world
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(3.5, 0.4, 0.0)),
				shape: Shape::Box {
					half_extents: Vec3::splat(0.4),
				},
				body_type: BodyType::Dynamic,
				mass: 15.0,
				..Default::default()
			})
			.unwrap();

		let char_body = spawn_kinematic_capsule(&mut world, Vec3::new(0.0, 0.865, 0.0), standing_capsule());
		let mut kcc =
			KinematicCharacterController::from_body(&world, char_body, CharacterControllerConfig::default()).unwrap();

		let dt = 1.0 / 60.0;
		for _ in 0..100 {
			kcc.move_character(&mut world, Vec3::new(4.0 * dt, -2.0 * dt, 0.2 * dt), dt);
			world.step(dt);
		}
		(
			kcc.pose(),
			kcc.is_grounded(),
			*world.body(crate_body).unwrap().pose,
		)
	}

	let (p1, g1, b1) = run_once();
	let (p2, g2, b2) = run_once();
	assert_eq!(g1, g2);
	assert_eq!(p1.position.x.to_bits(), p2.position.x.to_bits());
	assert_eq!(p1.position.y.to_bits(), p2.position.y.to_bits());
	assert_eq!(p1.position.z.to_bits(), p2.position.z.to_bits());
	assert_eq!(b1.position.x.to_bits(), b2.position.x.to_bits());
	assert_eq!(b1.position.y.to_bits(), b2.position.y.to_bits());
	assert_eq!(b1.position.z.to_bits(), b2.position.z.to_bits());
	let _ = PI;
}
