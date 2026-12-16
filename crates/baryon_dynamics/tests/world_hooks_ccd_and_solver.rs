// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

//! Integration tests for contact filter/modify hooks, CCD edge cases, and solver scaling.

use baryon_collision::{CompoundChild, HeightfieldData, Shape, StaticMeshData};
use baryon_core::{BodyHandle, BodyPairKey, BodyType, LockAxis};
use baryon_dynamics::{
	BodyDesc, CollisionEvent, ContactFilter, ContactFilterContext, ContactModify, ContactModifyContext, JointDesc,
	PhysicsWorld,
};
use baryon_math::{Pose, Quat, Vec3};
use std::sync::Arc;

struct RejectOnePair(BodyPairKey);
impl ContactFilter for RejectOnePair {
	fn should_collide(&self, ctx: &ContactFilterContext<'_>) -> bool {
		assert!(ctx.body_a <= ctx.body_b);
		BodyPairKey::new(ctx.body_a, ctx.body_b) != self.0
	}
}

struct ConveyorModify {
	reject_pair: Option<BodyPairKey>,
	tangent_vel: Vec3,
}
impl ContactModify for ConveyorModify {
	fn modify_contacts(&self, ctx: &mut ContactModifyContext<'_>) -> bool {
		if self.reject_pair == Some(ctx.pair) {
			return false;
		}
		ctx.manifold.set_friction_override(Some(2.0));
		ctx.manifold.set_restitution_override(Some(0.0));
		ctx.manifold.set_rolling_friction_override(Some(0.1));
		ctx.manifold.tangent_velocity = self.tangent_vel;
		true
	}
}

#[test]
fn hooks_filter_modify_discard_and_determinism() {
	let mut w = PhysicsWorld::new();
	w.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
	let floor = w
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, -0.5, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::new(20.0, 0.5, 20.0),
			},
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();
	let box_filtered = w
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(-3.0, 0.45, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.5),
			},
			..Default::default()
		})
		.unwrap();
	let box_conveyor = w
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 0.45, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.5),
			},
			..Default::default()
		})
		.unwrap();
	let box_discarded = w
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(3.0, 0.45, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.5),
			},
			..Default::default()
		})
		.unwrap();

	w.set_contact_filter(Some(Box::new(RejectOnePair(BodyPairKey::new(box_filtered, floor)))));
	w.set_contact_modify(Some(Box::new(ConveyorModify {
		reject_pair: Some(BodyPairKey::new(box_discarded, floor)),
		tangent_vel: Vec3::new(4.0, 0.0, 0.0),
	})));

	for _ in 0..25 {
		w.step(1.0 / 60.0);
	}

	assert!(w.body(box_filtered).unwrap().pose.position.y < 0.0);
	assert!(w.body(box_discarded).unwrap().pose.position.y < 0.0);
	assert!(w.body(box_conveyor).unwrap().pose.position.y > 0.4);
	assert!(w.body(box_conveyor).unwrap().pose.position.x.abs() > 0.05);
	assert!(!w.last_collision_events().iter().any(|ev| matches!(
		ev,
		CollisionEvent::CollisionEnter { body_a, body_b, .. }
		if BodyPairKey::new(*body_a, *body_b) == BodyPairKey::new(box_discarded, floor)
			|| BodyPairKey::new(*body_a, *body_b) == BodyPairKey::new(box_filtered, floor)
	)));

	w.set_contact_modify(None);
	w.step(1.0 / 60.0);
	let conveyor_manifold = w.manifold(&BodyPairKey::new(box_conveyor, floor)).unwrap();
	assert_eq!(conveyor_manifold.friction_override(), None);
	assert_eq!(conveyor_manifold.restitution_override(), None);
	assert_eq!(conveyor_manifold.rolling_friction_override(), None);
	assert_eq!(conveyor_manifold.tangent_velocity, Vec3::ZERO);

	let build_many = |threads: usize| -> PhysicsWorld {
		let mut world = PhysicsWorld::new();
		let mut s = *world.settings();
		s.thread_count = threads;
		world.set_settings(s);
		world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
		let _fl = world
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(0.0, -0.5, 0.0)),
				shape: Shape::Box {
					half_extents: Vec3::new(100.0, 0.5, 100.0),
				},
				body_type: BodyType::Static,
				..Default::default()
			})
			.unwrap();
		for i in 0..80 {
			world
				.create_body(BodyDesc {
					pose: Pose::from_position(Vec3::new(i as f32 * 1.5, 0.45, 0.0)),
					shape: Shape::Box {
						half_extents: Vec3::splat(0.5),
					},
					..Default::default()
				})
				.unwrap();
		}
		world.set_contact_modify(Some(Box::new(ConveyorModify {
			reject_pair: None,
			tangent_vel: Vec3::new(2.0, 0.0, 0.0),
		})));
		world
	};
	let mut w1 = build_many(1);
	let mut w4 = build_many(4);
	for _ in 0..5 {
		w1.step(1.0 / 60.0);
		w4.step(1.0 / 60.0);
	}
	for (v1, v4) in w1.iter_bodies().zip(w4.iter_bodies()) {
		assert_eq!(
			v1.pose.position.to_array().map(f32::to_bits),
			v4.pose.position.to_array().map(f32::to_bits)
		);
		assert_eq!(
			v1.motion.linear_velocity.to_array().map(f32::to_bits),
			v4.motion.linear_velocity.to_array().map(f32::to_bits)
		);
	}
}

fn run_rod_vs_wall(filter_wall: bool, ang_speed: f32) -> Vec3 {
	let mut world = PhysicsWorld::new();
	let wall = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 0.0, 1.0)),
			shape: Shape::Box {
				half_extents: Vec3::new(5.0, 2.0, 0.02),
			},
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();

	let rod = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 0.0, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::new(2.0, 0.05, 0.05),
			},
			angular_velocity: Vec3::new(0.0, -ang_speed, 0.0),
			linear_damping: 0.0,
			angular_damping: 0.0,
			use_ccd: true,
			..Default::default()
		})
		.unwrap();

	if filter_wall {
		world.set_contact_filter(Some(Box::new(RejectOnePair(BodyPairKey::new(rod, wall)))));
	}

	world.step(1.0 / 60.0);
	let pose = world.body(rod).unwrap().pose;
	pose.transform_point(Vec3::new(2.0, 0.0, 0.0))
}

#[test]
fn rotational_ccd_prevents_tunneling_and_respects_contact_filter() {
	let tip_blocked = run_rod_vs_wall(false, 40.0);
	assert!(
		tip_blocked.z > 0.5 && tip_blocked.z < 1.05 && tip_blocked.x > 0.0,
		"rod tip tunneled or did not rotate toward wall: tip = {tip_blocked:?}"
	);

	let tip_filtered = run_rod_vs_wall(true, 40.0);
	assert!(
		tip_filtered.z > 1.15,
		"filtered rod should sweep freely past wall: tip = {tip_filtered:?}"
	);

	let tip_large_angle = run_rod_vs_wall(false, 220.0);
	assert!(
		tip_large_angle.z > 0.5 && tip_large_angle.z < 1.05 && tip_large_angle.x > 0.0,
		"large-angle rod tunneled through wall: tip = {tip_large_angle:?}"
	);
}

#[test]
fn rotational_ccd_compound_vs_static_mesh() {
	let mut world = PhysicsWorld::new();
	let verts = [
		Vec3::new(-5.0, -2.0, 1.0),
		Vec3::new(5.0, -2.0, 1.0),
		Vec3::new(5.0, 2.0, 1.0),
		Vec3::new(-5.0, 2.0, 1.0),
	];
	let indices = [0u32, 1, 2, 0, 2, 3];
	let mesh = Arc::new(StaticMeshData::new(&verts, &indices).unwrap());
	let _wall = world
		.create_body(BodyDesc {
			pose: Pose::IDENTITY,
			shape: Shape::StaticMesh(mesh),
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();

	let prop: BodyHandle = world
		.create_body(BodyDesc {
			pose: Pose::IDENTITY,
			shape: Shape::compound(vec![
				CompoundChild::new(
					Shape::Box {
						half_extents: Vec3::new(0.8, 0.05, 0.05),
					},
					Pose::from_position(Vec3::new(1.2, 0.0, 0.0)),
				),
				CompoundChild::new(
					Shape::Box {
						half_extents: Vec3::new(0.8, 0.05, 0.05),
					},
					Pose::from_position(Vec3::new(-1.2, 0.0, 0.0)),
				),
			]),
			angular_velocity: Vec3::new(0.0, -45.0, 0.0),
			linear_damping: 0.0,
			angular_damping: 0.0,
			use_ccd: true,
			..Default::default()
		})
		.unwrap();

	world.step(1.0 / 60.0);
	let pose = world.body(prop).unwrap().pose;
	let tip_world = pose.transform_point(Vec3::new(2.0, 0.0, 0.0));
	assert!(
		tip_world.z > 0.5 && tip_world.z < 1.05 && tip_world.x > 0.0,
		"compound propeller tunneled through mesh wall: tip = {tip_world:?}"
	);
}

#[test]
fn spinning_cube_on_floor_not_frozen_and_ccd_flag_resets() {
	let mut world = PhysicsWorld::new();
	world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
	let _floor = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, -0.5, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::new(10.0, 0.5, 10.0),
			},
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();

	let cube = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 0.5, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.5),
			},
			angular_velocity: Vec3::new(0.0, 12.0, 0.0),
			use_ccd: true,
			..Default::default()
		})
		.unwrap();

	let initial_rot = world.body(cube).unwrap().pose.orientation;
	for _ in 0..5 {
		world.step(1.0 / 60.0);
	}
	let view = world.body(cube).unwrap();
	assert!(
		view.pose.orientation.angle_between(initial_rot) > 0.2,
		"spinning cube on floor should rotate freely"
	);
	assert!(!view.state.is_ccd_integrated());
}

#[test]
fn parallel_broadphase_and_large_island_bit_identical_t1_vs_t4() {
	let build_world = |threads: usize| -> (PhysicsWorld, Vec<BodyHandle>) {
		let mut world = PhysicsWorld::new();
		let mut s = *world.settings();
		s.thread_count = threads;
		s.set_sleeping(false);
		world.set_settings(s);
		world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));

		world
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(0.0, -0.5, 0.0)),
				shape: Shape::Box {
					half_extents: Vec3::new(50.0, 0.5, 50.0),
				},
				body_type: BodyType::Static,
				..Default::default()
			})
			.unwrap();

		let mut handles = Vec::with_capacity(320);
		for iy in 0..4 {
			for iz in 0..8 {
				for ix in 0..10 {
					let h = world
						.create_body(BodyDesc {
							pose: Pose::from_position(Vec3::new(
								(ix as f32 - 4.5) * 0.99,
								(iy as f32).mul_add(0.98, 0.49),
								(iz as f32 - 3.5) * 0.99,
							)),
							shape: Shape::Box {
								half_extents: Vec3::splat(0.5),
							},
							..Default::default()
						})
						.unwrap();
					handles.push(h);
				}
			}
		}
		(world, handles)
	};

	let (mut w1, h1) = build_world(1);
	let (mut w4, h4) = build_world(4);
	for _ in 0..6 {
		w1.step(1.0 / 60.0);
		w4.step(1.0 / 60.0);
	}
	assert_eq!(w1.last_step_profile().island_count, 1);
	assert_eq!(w4.last_step_profile().island_count, 1);
	assert!(w1.last_step_profile().manifold_count >= 256);

	for (a, b) in h1.iter().zip(h4.iter()) {
		let va = w1.body(*a).unwrap();
		let vb = w4.body(*b).unwrap();
		assert_eq!(
			va.pose.position.to_array().map(f32::to_bits),
			vb.pose.position.to_array().map(f32::to_bits)
		);
		assert_eq!(
			va.pose.orientation.to_array().map(f32::to_bits),
			vb.pose.orientation.to_array().map(f32::to_bits)
		);
		assert_eq!(
			va.motion.linear_velocity.to_array().map(f32::to_bits),
			vb.motion.linear_velocity.to_array().map(f32::to_bits)
		);
		assert_eq!(
			va.motion.angular_velocity.to_array().map(f32::to_bits),
			vb.motion.angular_velocity.to_array().map(f32::to_bits)
		);
	}
}

#[test]
fn thin_plate_ccd_and_body_mut_swap_remove_consistency() {
	let mut world = PhysicsWorld::new();
	world.set_acceleration_field(Vec3::ZERO);
	world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::ZERO),
			shape: Shape::Box {
				half_extents: Vec3::new(20.0, 0.025, 20.0),
			},
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();
	let plate = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 0.4, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::new(5.0, 0.025, 5.0),
			},
			mass: 1.0,
			linear_velocity: Vec3::new(0.0, -50.0, 0.0),
			use_ccd: true,
			..Default::default()
		})
		.unwrap();
	let dummy = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(100.0, 100.0, 100.0)),
			locked_axes: LockAxis::LOCK_2D,
			..Default::default()
		})
		.unwrap();
	let extra = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(-100.0, 100.0, 100.0)),
			..Default::default()
		})
		.unwrap();

	let j_keep = world.create_joint(JointDesc::distance(dummy, extra, 200.0)).unwrap();
	world.joint_mut(j_keep).unwrap().set_collide_connected(false);
	world.destroy_body(dummy).unwrap();
	assert!(!world.is_body_alive(dummy));
	assert!(world.is_body_alive(extra));
	assert!(world.joint(j_keep).is_err());

	for _ in 0..5 {
		world.step(1.0 / 60.0);
	}
	assert!(world.body(plate).unwrap().pose.position.y > 0.0);
}

#[test]
fn compound_collides_with_static_mesh_and_heightfield() {
	let verts = vec![
		Vec3::new(-5.0, 0.0, -5.0),
		Vec3::new(5.0, 0.0, -5.0),
		Vec3::new(5.0, 0.0, 5.0),
		Vec3::new(-5.0, 0.0, 5.0),
	];
	let mesh = Arc::new(StaticMeshData::new(&verts, &[0, 2, 1, 0, 3, 2]).unwrap());
	let compound = Shape::compound(vec![
		CompoundChild::new(
			Shape::Sphere { radius: 0.4 },
			Pose::from_position(Vec3::new(-0.4, 0.0, 0.0)),
		),
		CompoundChild::new(
			Shape::Sphere { radius: 0.4 },
			Pose::from_position(Vec3::new(0.4, 0.0, 0.0)),
		),
	]);

	let mut world_mesh = PhysicsWorld::new();
	world_mesh.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
	world_mesh
		.create_body(BodyDesc {
			shape: Shape::StaticMesh(mesh),
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();
	let b_mesh = world_mesh
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 1.0, 0.0)),
			shape: compound.clone(),
			..Default::default()
		})
		.unwrap();
	for _ in 0..90 {
		world_mesh.step(1.0 / 60.0);
	}
	let y_mesh = world_mesh.body(b_mesh).unwrap().pose.position.y;
	assert!(
		y_mesh > 0.25 && y_mesh < 0.65,
		"compound fell through StaticMesh: y={y_mesh}"
	);

	let hf = Arc::new(HeightfieldData::new(5, 5, 2.0, vec![0.0; 25], true));
	let mut world_hf = PhysicsWorld::new();
	world_hf.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
	world_hf
		.create_body(BodyDesc {
			shape: Shape::Heightfield(hf),
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();
	let b_hf = world_hf
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 1.0, 0.0)),
			shape: compound,
			..Default::default()
		})
		.unwrap();
	for _ in 0..90 {
		world_hf.step(1.0 / 60.0);
	}
	let y_hf = world_hf.body(b_hf).unwrap().pose.position.y;
	assert!(
		y_hf > 0.25 && y_hf < 0.65,
		"compound fell through Heightfield: y={y_hf}"
	);
}

#[test]
fn substepping_applies_full_external_force_across_substeps() {
	let mut world = PhysicsWorld::new();
	let mut settings = *world.settings();
	settings.set_substepping(true);
	settings.substep_count = 4;
	world.set_settings(settings);
	world.set_acceleration_field(Vec3::ZERO);

	let body = world
		.create_body(BodyDesc {
			mass: 2.0,
			linear_damping: 0.0,
			..Default::default()
		})
		.unwrap();
	world
		.body_mut(body)
		.unwrap()
		.apply_force(Vec3::new(120.0, 0.0, 0.0))
		.unwrap();
	world.step(1.0 / 60.0);

	// Expected dv = (F / m) * dt = (120 / 2) * (1/60) = 1.0 m/s across all 4 substeps.
	let vx = world.body(body).unwrap().motion.linear_velocity.x;
	assert!((vx - 1.0).abs() < 1e-3, "expected vx ~= 1.0 under 4 substeps, got {vx}");
}

#[test]
fn dynamic_trigger_across_islands_does_not_corrupt_floor_contact() {
	let mut world = PhysicsWorld::new();
	world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
	world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, -0.5, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::new(10.0, 0.5, 10.0),
			},
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();
	let solid = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 0.5, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.5),
			},
			..Default::default()
		})
		.unwrap();
	let _trigger = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 0.5, 0.0)),
			shape: Shape::Sphere { radius: 0.6 },
			is_trigger: true,
			gravity_scale: 0.0,
			..Default::default()
		})
		.unwrap();

	for _ in 0..60 {
		world.step(1.0 / 60.0);
	}
	let y = world.body(solid).unwrap().pose.position.y;
	assert!(
		y > 0.45 && y < 0.55,
		"trigger overlap corrupted solid floor support: y={y}"
	);
}

#[test]
fn speculative_contact_does_not_halt_body_in_mid_air() {
	let mut world = PhysicsWorld::new();
	let mut settings = *world.settings();
	settings.set_speculative_contacts(true);
	settings.max_speculative_distance = 0.5;
	world.set_settings(settings);
	world.set_acceleration_field(Vec3::ZERO);

	world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, -0.5, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::new(10.0, 0.5, 10.0),
			},
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();
	// Start 0.3m above floor (within max_speculative_distance=0.5) moving down slowly at -1 m/s.
	let ball = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 0.8, 0.0)),
			shape: Shape::Sphere { radius: 0.5 },
			linear_velocity: Vec3::new(0.0, -1.0, 0.0),
			linear_damping: 0.0,
			..Default::default()
		})
		.unwrap();

	world.step(1.0 / 60.0);
	let vy = world.body(ball).unwrap().motion.linear_velocity.y;
	assert!(vy < -0.9, "speculative contact halted body in mid-air: vy={vy}");
}

#[test]
fn ccd_respects_joint_collide_connected_false_and_kinematic_initial_velocity() {
	let mut world = PhysicsWorld::new();
	world.set_acceleration_field(Vec3::ZERO);

	let kin = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 5.0, 0.0)),
			body_type: BodyType::Kinematic,
			linear_velocity: Vec3::new(6.0, 0.0, 0.0),
			..Default::default()
		})
		.unwrap();
	assert_eq!(
		world.body(kin).unwrap().motion.linear_velocity,
		Vec3::new(6.0, 0.0, 0.0)
	);

	let wall = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(1.0, 0.0, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::new(0.1, 2.0, 2.0),
			},
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();
	let bullet = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(-0.5, 0.0, 0.0)),
			shape: Shape::Sphere { radius: 0.2 },
			linear_velocity: Vec3::new(200.0, 0.0, 0.0),
			use_ccd: true,
			..Default::default()
		})
		.unwrap();
	let jh = world
		.create_joint(JointDesc::spring(wall, bullet, 1.5, 0.0, 0.0))
		.unwrap();
	world.joint_mut(jh).unwrap().set_collide_connected(false);

	world.step(1.0 / 60.0);
	assert!(
		world.body(bullet).unwrap().pose.position.x > 1.5,
		"CCD should ignore joint-connected obstacle when collide_connected=false"
	);
	assert!(world.body(kin).unwrap().pose.position.x > 0.05);
}

#[test]
fn sweep_box_rejects_partial_non_positive_extents() {
	let mut world = PhysicsWorld::new();
	world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(5.0, 0.0, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(1.0),
			},
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();

	assert!(
		world
			.sweep_box(
				Vec3::ZERO,
				Vec3::new(1.0, -1.0, 1.0),
				Quat::IDENTITY,
				Vec3::X,
				10.0,
				u32::MAX
			)
			.is_none()
	);
	assert!(
		world
			.sweep_box(
				Vec3::ZERO,
				Vec3::new(1.0, 0.0, 1.0),
				Quat::IDENTITY,
				Vec3::X,
				10.0,
				u32::MAX
			)
			.is_none()
	);
	assert!(
		world
			.sweep_box(
				Vec3::ZERO,
				Vec3::new(0.5, 0.5, 0.5),
				Quat::IDENTITY,
				Vec3::X,
				10.0,
				u32::MAX
			)
			.is_some()
	);
}

#[test]
fn speculative_contact_ignores_gap_in_concave_compound() {
	let mut world = PhysicsWorld::new();
	let mut settings = *world.settings();
	settings.set_speculative_contacts(true);
	settings.max_speculative_distance = 0.5;
	world.set_settings(settings);
	world.set_acceleration_field(Vec3::ZERO);

	// Gate made of two pillars separated by a 2.0 m gap along X (no collider at x = 0).
	let gate = Shape::compound(vec![
		CompoundChild::new(
			Shape::Box {
				half_extents: Vec3::new(0.5, 1.0, 0.5),
			},
			Pose::from_position(Vec3::new(-1.5, 0.0, 0.0)),
		),
		CompoundChild::new(
			Shape::Box {
				half_extents: Vec3::new(0.5, 1.0, 0.5),
			},
			Pose::from_position(Vec3::new(1.5, 0.0, 0.0)),
		),
	]);
	world
		.create_body(BodyDesc {
			pose: Pose::IDENTITY,
			shape: gate,
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();

	let ball = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 0.0, 0.85)),
			shape: Shape::Sphere { radius: 0.4 },
			linear_velocity: Vec3::new(0.0, 0.0, -5.0),
			linear_damping: 0.0,
			..Default::default()
		})
		.unwrap();

	for _ in 0..30 {
		world.step(1.0 / 60.0);
	}
	let v = world.body(ball).unwrap();
	assert!(
		v.pose.position.z < -0.5,
		"ball hit phantom speculative contact in compound gap: z={}",
		v.pose.position.z
	);
	assert!(
		(v.motion.linear_velocity.z - (-5.0)).abs() < 1e-3,
		"velocity altered in empty gap: {:?}",
		v.motion.linear_velocity
	);
}

#[test]
fn wake_invariants_for_body_type_position_and_joint_collide_connected() {
	let mut world = PhysicsWorld::new();
	world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
	let mut settings = *world.settings();
	settings.set_sleeping(true);
	settings.time_to_sleep = 0.2;
	world.set_settings(settings);

	let floor = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, -0.5, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::new(5.0, 0.5, 5.0),
			},
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();
	let cube = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 0.5, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.5),
			},
			..Default::default()
		})
		.unwrap();

	for _ in 0..90 {
		world.step(1.0 / 60.0);
	}
	assert!(world.body(cube).unwrap().is_sleeping());

	// 1. Converting supporting static floor to dynamic must wake the sleeping cube on top.
	world.body_mut(floor).unwrap().set_body_type(BodyType::Dynamic);
	assert!(!world.body(cube).unwrap().is_sleeping());
	world.body_mut(floor).unwrap().set_body_type(BodyType::Static);

	for _ in 0..90 {
		world.step(1.0 / 60.0);
	}
	assert!(world.body(cube).unwrap().is_sleeping());

	// 2. Moving a distant static obstacle onto the sleeping cube must wake it.
	let mover = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(20.0, 0.5, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.4),
			},
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();
	world
		.body_mut(mover)
		.unwrap()
		.set_position(Vec3::new(0.0, 0.5, 0.0))
		.unwrap();
	assert!(!world.body(cube).unwrap().is_sleeping());
	world.destroy_body(mover).unwrap();

	// 3. Toggling collide_connected on a joint between sleeping bodies must wake them.
	let partner = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(3.0, 0.5, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.5),
			},
			..Default::default()
		})
		.unwrap();
	let jh = world.create_joint(JointDesc::distance(cube, partner, 3.0)).unwrap();
	for _ in 0..90 {
		world.step(1.0 / 60.0);
	}
	assert!(world.body(cube).unwrap().is_sleeping());
	assert!(world.body(partner).unwrap().is_sleeping());

	world.joint_mut(jh).unwrap().set_collide_connected(false);
	assert!(!world.body(cube).unwrap().is_sleeping());
	assert!(!world.body(partner).unwrap().is_sleeping());
}
