// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

//! Cross-feature physics integration tests verifying interaction between shapes,
//! joints, motors, CCD, sleeping, islands, raycasts/sweeps, and multi-thread determinism.

#![forbid(unsafe_code)]

mod common;

use baryon::collision::{CompoundChild, HeightfieldData, StaticMeshData};
use baryon::math::{Pose, Quat, Vec3};
use baryon::{BodyDesc, BodyType, CollisionEvent, CollisionFilter, JointDesc, LockAxis, PhysicsWorld, Shape};
use common::{
	DT, add_dynamic_box, add_dynamic_sphere, add_static_box, assert_worlds_bit_identical, measure_profile_summary,
	world_with_threads,
};
use std::sync::Arc;

fn default_world_with_gravity(thread_count: usize) -> PhysicsWorld {
	let mut world = world_with_threads(thread_count);
	world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
	world
}

fn build_flat_static_mesh(half_w: f32, half_l: f32, y: f32) -> StaticMeshData {
	let verts = vec![
		Vec3::new(-half_w, y, -half_l),
		Vec3::new(-half_w, y, half_l),
		Vec3::new(half_w, y, half_l),
		Vec3::new(half_w, y, -half_l),
	];
	let indices = vec![0, 1, 2, 0, 2, 3];
	StaticMeshData::new(&verts, &indices).expect("valid flat static mesh")
}

#[test]
fn shapes_breakable_joints_and_motors_under_gravity() {
	let mut world = default_world_with_gravity(1);

	let anchor = add_static_box(&mut world, Vec3::new(0.0, 5.0, 0.0), Vec3::splat(0.3));
	let arm = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(1.0, 5.0, 0.0)),
			shape: Shape::Capsule {
				radius: 0.15,
				height: 1.2,
			},
			body_type: BodyType::Dynamic,
			mass: 4.0,
			..Default::default()
		})
		.unwrap();

	world
		.create_joint(
			JointDesc::revolute(anchor, arm, Vec3::Z, Vec3::Z)
				.with_anchors(Vec3::ZERO, Vec3::new(-1.0, 0.0, 0.0))
				.with_collide_connected(false)
				.with_motor(8.0, 500.0),
		)
		.unwrap();

	let support = add_static_box(&mut world, Vec3::new(4.0, 6.0, 0.0), Vec3::splat(0.3));
	let heavy_cyl = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(4.0, 5.0, 0.0)),
			shape: Shape::Cylinder {
				radius: 0.4,
				half_height: 0.5,
			},
			body_type: BodyType::Dynamic,
			mass: 25.0,
			..Default::default()
		})
		.unwrap();
	let breakable_joint = world
		.create_joint(
			JointDesc::fixed(support, heavy_cyl)
				.with_collide_connected(false)
				.with_break_force(50.0, 50.0),
		)
		.unwrap();

	let cone = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(-3.0, 4.0, 0.0)),
			shape: Shape::Cone {
				radius: 0.35,
				height: 0.8,
			},
			body_type: BodyType::Dynamic,
			mass: 2.0,
			..Default::default()
		})
		.unwrap();
	let ball = add_dynamic_sphere(&mut world, Vec3::new(-3.0, 2.5, 0.0), 0.3, 1.5);
	world.create_joint(JointDesc::distance(cone, ball, 1.5)).unwrap();

	let mut saw_break_event = false;
	let initial_arm_pos = world.body(arm).unwrap().pose.position;
	for _ in 0..45 {
		world.step(DT);
		for ev in world.last_joint_break_events() {
			if ev.joint == breakable_joint {
				saw_break_event = true;
			}
		}
	}

	assert!(saw_break_event);
	assert!(world.joint(breakable_joint).unwrap().common.is_broken);
	assert!(world.body(heavy_cyl).unwrap().pose.position.y < 4.5);
	assert!((world.body(arm).unwrap().pose.position - initial_arm_pos).length() > 0.1);
}

#[test]
fn compound_heightfield_static_mesh_with_raycast_sweep_and_filter() {
	let mut world = default_world_with_gravity(1);

	let mesh = Arc::new(build_flat_static_mesh(10.0, 10.0, 0.0));
	world
		.create_body(BodyDesc {
			pose: Pose::IDENTITY,
			shape: Shape::StaticMesh(mesh),
			body_type: BodyType::Static,
			filter: CollisionFilter {
				layer: 0x0001,
				mask: 0x0001,
			},
			..Default::default()
		})
		.unwrap();

	let hf = Arc::new(HeightfieldData::new(5, 5, 1.0, vec![0.2_f32; 25], true));
	let hf_body = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(15.0, 0.0, 0.0)),
			shape: Shape::Heightfield(hf),
			body_type: BodyType::Static,
			filter: CollisionFilter {
				layer: 0x0001,
				mask: 0x0001,
			},
			..Default::default()
		})
		.unwrap();

	let compound_shape = Shape::compound(vec![
		CompoundChild::new(
			Shape::Box {
				half_extents: Vec3::new(0.5, 0.25, 0.5),
			},
			Pose::IDENTITY,
		),
		CompoundChild::new(
			Shape::Sphere { radius: 0.3 },
			Pose::from_position(Vec3::new(0.0, 0.45, 0.0)),
		),
	]);
	let solid_compound = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 1.2, 0.0)),
			shape: compound_shape,
			body_type: BodyType::Dynamic,
			mass: 3.0,
			filter: CollisionFilter {
				layer: 0x0001,
				mask: 0x0001,
			},
			..Default::default()
		})
		.unwrap();

	let ghost_sphere = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(2.5, 1.2, 0.0)),
			shape: Shape::Sphere { radius: 0.35 },
			body_type: BodyType::Dynamic,
			mass: 1.0,
			filter: CollisionFilter {
				layer: 0x0002,
				mask: 0x0002,
			},
			..Default::default()
		})
		.unwrap();

	for _ in 0..60 {
		world.step(DT);
	}

	let comp_pos = world.body(solid_compound).unwrap().pose.position;
	let ghost_pos = world.body(ghost_sphere).unwrap().pose.position;
	assert!(comp_pos.y > 0.0 && comp_pos.y < 1.0);
	assert!(ghost_pos.y < -0.5);

	let hit = world
		.raycast(Vec3::new(comp_pos.x, 5.0, comp_pos.z), Vec3::NEG_Y, 10.0, 0x0001)
		.expect("raycast hits compound");
	assert_eq!(hit.body, Some(solid_compound));

	let sweep_hf = world
		.sweep_sphere(Vec3::new(15.0, 3.0, 0.0), 0.25, Vec3::NEG_Y, 5.0, 0x0001)
		.expect("sweep hits heightfield");
	assert_eq!(sweep_hf.body, Some(hf_body));
}

#[test]
fn linkage_and_lock_axis_with_rotational_ccd() {
	let mut world = world_with_threads(1);
	world.set_acceleration_field(Vec3::ZERO);

	let wall = add_static_box(&mut world, Vec3::new(0.9, 0.0, 0.0), Vec3::new(0.04, 1.5, 1.5));
	let blade = world
		.create_body(BodyDesc {
			pose: Pose::new(Vec3::ZERO, Quat::from_rotation_y(-0.8)),
			shape: Shape::Box {
				half_extents: Vec3::new(1.2, 0.05, 0.05),
			},
			body_type: BodyType::Dynamic,
			mass: 2.0,
			linear_damping: 0.0,
			angular_damping: 0.0,
			use_ccd: true,
			locked_axes: LockAxis::LINEAR_ALL | LockAxis::ANGULAR_X | LockAxis::ANGULAR_Z,
			angular_velocity: Vec3::new(0.0, 120.0, 0.0),
			..Default::default()
		})
		.unwrap();

	let child_tip = add_dynamic_sphere(&mut world, Vec3::new(0.6, 0.0, 0.0), 0.1, 0.5);
	world
		.body_mut(child_tip)
		.unwrap()
		.set_parent(Some(blade), Vec3::new(0.6, 0.0, 0.0), Quat::IDENTITY)
		.unwrap();

	let mut had_wall_interaction = false;
	for _ in 0..8 {
		world.step(DT);
		if world.last_collision_events().iter().any(|ev| match ev {
			CollisionEvent::CollisionEnter { body_a, body_b, .. } => {
				(*body_a == blade && *body_b == wall) || (*body_a == wall && *body_b == blade)
			}
			_ => false,
		}) || !world.contacts_for_body(wall).is_empty()
		{
			had_wall_interaction = true;
		}
	}

	assert!(world.body(blade).unwrap().pose.position.length() < 1e-4);
	assert!((world.body(child_tip).unwrap().pose.position.length() - 0.6).abs() < 0.05);
	let ang_vel = world.body(blade).unwrap().motion.angular_velocity;
	assert!(had_wall_interaction || ang_vel.y < 115.0);
}

#[test]
fn revolute_motor_high_rpm_spinning_arm_vs_thin_wall_ccd() {
	let mut world = world_with_threads(1);
	world.set_acceleration_field(Vec3::ZERO);

	let hub = add_static_box(&mut world, Vec3::ZERO, Vec3::splat(0.15));
	let arm = world
		.create_body(BodyDesc {
			pose: Pose::new(Vec3::ZERO, Quat::from_rotation_y(-0.6)),
			shape: Shape::Box {
				half_extents: Vec3::new(1.2, 0.05, 0.05),
			},
			body_type: BodyType::Dynamic,
			mass: 2.0,
			linear_damping: 0.0,
			angular_damping: 0.0,
			use_ccd: true,
			angular_velocity: Vec3::new(0.0, 100.0, 0.0),
			..Default::default()
		})
		.unwrap();
	world
		.create_joint(
			JointDesc::revolute(hub, arm, Vec3::Y, Vec3::Y)
				.with_collide_connected(false)
				.with_motor(120.0, 2000.0),
		)
		.unwrap();

	let thin_wall = add_static_box(&mut world, Vec3::new(0.95, 0.0, 0.0), Vec3::new(0.04, 1.5, 1.5));

	let mut wall_hit = false;
	let mut min_ang_y = f32::MAX;
	for _ in 0..10 {
		world.step(DT);
		min_ang_y = min_ang_y.min(world.body(arm).unwrap().motion.angular_velocity.y);
		if !world.contacts_for_body(thin_wall).is_empty()
			|| world.last_collision_events().iter().any(|ev| {
				matches!(
					ev,
					CollisionEvent::CollisionEnter { body_a, body_b, .. }
						if (*body_a == arm && *body_b == thin_wall) || (*body_a == thin_wall && *body_b == arm)
				)
			}) {
			wall_hit = true;
		}
	}

	assert!(wall_hit || min_ang_y < 95.0);
}

#[test]
fn articulated_joint_chain_single_island_and_solver_convergence() {
	let mut world = default_world_with_gravity(4);

	let root = add_static_box(&mut world, Vec3::new(0.0, 12.0, 0.0), Vec3::splat(0.3));
	let mut prev = root;
	let mut links = Vec::new();

	for i in 1..=16 {
		let pos = Vec3::new((i as f32) * 0.6, 12.0, 0.0);
		let link = add_dynamic_box(&mut world, pos, Vec3::new(0.25, 0.15, 0.15), 1.0);
		let desc = if i % 2 == 0 {
			JointDesc::ball_socket(prev, link)
				.with_anchors(Vec3::new(0.3, 0.0, 0.0), Vec3::new(-0.3, 0.0, 0.0))
				.with_collide_connected(false)
		} else {
			JointDesc::revolute(prev, link, Vec3::Z, Vec3::Z)
				.with_anchors(Vec3::new(0.3, 0.0, 0.0), Vec3::new(-0.3, 0.0, 0.0))
				.with_collide_connected(false)
		};
		world.create_joint(desc).unwrap();
		links.push(link);
		prev = link;
	}

	for _ in 0..60 {
		world.step(DT);
	}

	assert_eq!(world.last_step_profile().island_count, 1);
	for pair in links.windows(2) {
		let d = (world.body(pair[0]).unwrap().pose.position - world.body(pair[1]).unwrap().pose.position).length();
		assert!(d.is_finite() && d < 0.85, "link separation diverged: {d}");
	}
}

#[test]
fn broadphase_bvh_updates_triggers_and_raycast() {
	let mut world = world_with_threads(4);
	world.set_acceleration_field(Vec3::ZERO);

	let trigger_zone = world
		.create_body(BodyDesc {
			pose: Pose::IDENTITY,
			shape: Shape::Box {
				half_extents: Vec3::new(0.5, 1.0, 1.0),
			},
			body_type: BodyType::Static,
			is_trigger: true,
			..Default::default()
		})
		.unwrap();

	let mover = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(-2.0, 0.0, 0.0)),
			shape: Shape::Sphere { radius: 0.3 },
			body_type: BodyType::Dynamic,
			mass: 1.0,
			linear_damping: 0.0,
			linear_velocity: Vec3::new(6.0, 0.0, 0.0),
			..Default::default()
		})
		.unwrap();

	let bvh_calls_before = world.bvh_update_leaf_calls();
	let mut entered = false;
	let mut exited = false;
	let mut max_pairs = 0usize;

	for _ in 0..60 {
		world.step(DT);
		max_pairs = max_pairs.max(world.last_step_profile().broadphase_pair_count);
		for ev in world.last_collision_events() {
			match *ev {
				CollisionEvent::TriggerEnter { body_a, body_b }
					if (body_a == mover && body_b == trigger_zone) || (body_a == trigger_zone && body_b == mover) =>
				{
					entered = true;
				}
				CollisionEvent::TriggerExit { body_a, body_b }
					if (body_a == mover && body_b == trigger_zone) || (body_a == trigger_zone && body_b == mover) =>
				{
					exited = true;
				}
				_ => {}
			}
		}
	}

	assert!(entered && exited);
	assert!(max_pairs >= 1);
	assert!(world.bvh_update_leaf_calls() > bvh_calls_before);

	let mover_pos = world.body(mover).unwrap().pose.position;
	assert!(mover_pos.x > 1.5);
	let ray_hit = world
		.raycast(Vec3::new(mover_pos.x, 2.0, 0.0), Vec3::NEG_Y, 5.0, u32::MAX)
		.expect("raycast hits moved sphere");
	assert_eq!(ray_hit.body, Some(mover));
}

#[test]
fn large_dynamic_cluster_broadphase_and_parallel_integrator() {
	let build = |threads: usize| {
		let mut w = default_world_with_gravity(threads);
		let mut settings = *w.settings();
		settings.set_sleeping(false);
		w.set_settings(settings);

		add_static_box(&mut w, Vec3::new(0.0, -0.5, 0.0), Vec3::new(50.0, 0.5, 50.0));

		for idx in 0..600 {
			let x = ((idx % 10) as f32).mul_add(0.9, -4.0);
			let y = (((idx / 10) % 6) as f32).mul_add(0.9, 1.0);
			let z = ((idx / 60) as f32).mul_add(0.9, -4.0);
			w.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(x, y, z)),
				shape: Shape::Box {
					half_extents: Vec3::splat(0.42),
				},
				body_type: BodyType::Dynamic,
				mass: 1.0,
				use_ccd: false,
				linear_velocity: Vec3::new(0.2 * ((idx % 3) as f32 - 1.0), -0.5, 0.1),
				angular_velocity: Vec3::new(0.3, -0.4, 0.2),
				..Default::default()
			})
			.unwrap();
		}
		assert_eq!(w.body_count(), 601);
		w
	};

	let mut w1 = build(1);
	let mut w4 = build(4);

	let p1 = measure_profile_summary(&mut w1, 2, 10, DT);
	let p4 = measure_profile_summary(&mut w4, 2, 10, DT);

	assert!(p1.max_broadphase_pairs > 100 && p4.max_broadphase_pairs > 100);
	assert_worlds_bit_identical(&w1, &w4);
}

#[test]
fn single_island_stack_solver_and_integrator_sleeping() {
	let mut world = default_world_with_gravity(2);
	add_static_box(&mut world, Vec3::new(0.0, -0.5, 0.0), Vec3::new(10.0, 0.5, 10.0));

	let mut stack = Vec::new();
	for i in 0..6 {
		let b = world
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(0.0, (i as f32).mul_add(1.0, 0.5), 0.0)),
				shape: Shape::Box {
					half_extents: Vec3::splat(0.5),
				},
				body_type: BodyType::Dynamic,
				mass: 1.0,
				linear_damping: 0.3,
				angular_damping: 0.3,
				..Default::default()
			})
			.unwrap();
		stack.push(b);
	}

	let mut saw_single_island = false;
	for _ in 0..180 {
		world.step(DT);
		if world.last_step_profile().island_count == 1 {
			saw_single_island = true;
		}
	}
	assert!(saw_single_island);
	assert!(stack.iter().all(|&b| world.body(b).unwrap().is_sleeping()));

	let bottom_y_before = world.body(stack[1]).unwrap().pose.position.y;
	world.destroy_body(stack[0]).unwrap();
	assert!(!world.body(stack[1]).unwrap().is_sleeping());
	for _ in 0..30 {
		world.step(DT);
	}
	assert!(world.body(stack[1]).unwrap().pose.position.y < bottom_y_before - 0.5);
}

#[test]
fn substepping_and_rotational_ccd_determinism_1_vs_4() {
	let build_substep = |threads: usize| {
		let mut w = default_world_with_gravity(threads);
		let mut settings = *w.settings();
		settings.set_substepping(true);
		settings.substep_count = 4;
		w.set_settings(settings);

		add_static_box(&mut w, Vec3::new(0.0, -0.5, 0.0), Vec3::new(20.0, 0.5, 20.0));
		for i in 0..48 {
			let x = ((i % 6) as f32).mul_add(1.1, -3.0);
			let y = ((i / 6) as f32).mul_add(1.1, 1.0);
			let z = (((i * 7) % 5) as f32).mul_add(0.5, -1.0);
			let b = add_dynamic_box(&mut w, Vec3::new(x, y, z), Vec3::splat(0.4), 1.5);
			w.body_mut(b)
				.unwrap()
				.set_angular_velocity(Vec3::new(1.5, -2.0, 0.7))
				.unwrap();
		}
		w
	};

	let mut w1 = build_substep(1);
	let mut w4 = build_substep(4);
	for _ in 0..60 {
		w1.step(DT);
		w4.step(DT);
	}
	assert_worlds_bit_identical(&w1, &w4);

	let build_ccd = |threads: usize| {
		let mut w = world_with_threads(threads);
		w.set_acceleration_field(Vec3::ZERO);
		for i in 0..8 {
			let z = (i as f32) * 3.0;
			add_static_box(&mut w, Vec3::new(0.9, 0.0, z), Vec3::new(0.04, 1.0, 1.0));
			w.create_body(BodyDesc {
				pose: Pose::new(Vec3::new(0.0, 0.0, z), Quat::from_rotation_y(-0.7)),
				shape: Shape::Box {
					half_extents: Vec3::new(1.2, 0.05, 0.05),
				},
				body_type: BodyType::Dynamic,
				mass: 2.0,
				linear_damping: 0.0,
				angular_damping: 0.0,
				use_ccd: true,
				angular_velocity: Vec3::new(0.0, (i as f32).mul_add(5.0, 110.0), 0.0),
				..Default::default()
			})
			.unwrap();
		}
		w
	};

	let mut wc1 = build_ccd(1);
	let mut wc4 = build_ccd(4);
	for _ in 0..30 {
		wc1.step(DT);
		wc4.step(DT);
	}
	assert_worlds_bit_identical(&wc1, &wc4);
}
