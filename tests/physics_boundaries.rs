// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

//! Boundary, validation, error-handling, and CCD corner-case tests via top-level `baryon`.

#![forbid(unsafe_code)]

mod common;

use baryon::collision::{DynamicBvh, StaticMeshData, Triangle};
use baryon::math::{Aabb, Mat3, Pose, Quat, Ray, Vec3};
use baryon::{
	BodyDesc, BodyHandle, BodyType, CollisionEvent, CollisionFilter, JointDesc, JointHandle, LockAxis, PhysicsError,
	PhysicsWorld, Shape,
};
use common::{DT, add_dynamic_box, add_dynamic_sphere, add_static_box, assert_worlds_bit_identical, world_with_threads};
use core::f32::consts::{FRAC_PI_2, FRAC_PI_4, PI, TAU};

fn signed_angle_around_axis(q: Quat, axis: Vec3) -> f32 {
	let qn = q.normalize();
	let (rot_axis, mut angle) = qn.to_axis_angle();
	if rot_axis.dot(axis) < 0.0 {
		angle = -angle;
	}
	if angle > PI {
		angle -= TAU;
	} else if angle < -PI {
		angle += TAU;
	}
	angle
}

#[test]
fn invalid_nan_and_non_positive_mass_rejected() {
	let mut world = PhysicsWorld::new();

	for bad_mass in [0.0, -1.0, -1e-6, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
		let res = world.create_body(BodyDesc {
			mass: bad_mass,
			..Default::default()
		});
		assert!(matches!(res, Err(PhysicsError::InvalidValue(_))));
	}

	let valid = add_dynamic_box(&mut world, Vec3::ZERO, Vec3::splat(0.5), 2.5);
	{
		let mut bm = world.body_mut(valid).unwrap();
		assert!(matches!(bm.set_mass(0.0), Err(PhysicsError::InvalidValue(_))));
		assert!(matches!(bm.set_mass(-3.0), Err(PhysicsError::InvalidValue(_))));
		assert!(matches!(bm.set_mass(f32::NAN), Err(PhysicsError::InvalidValue(_))));
		assert!(matches!(
			bm.set_position(Vec3::new(f32::NAN, 0.0, 0.0)),
			Err(PhysicsError::InvalidValue(_))
		));
		assert!(matches!(
			bm.set_linear_velocity(Vec3::new(0.0, f32::INFINITY, 0.0)),
			Err(PhysicsError::InvalidValue(_))
		));
	}
	assert_eq!(world.body_count(), 1);
}

#[test]
fn degenerate_shapes_mesh_and_singular_inertia_rejected() {
	let mut world = PhysicsWorld::new();

	let bad_shapes = [
		Shape::Sphere { radius: 0.0 },
		Shape::Sphere { radius: -0.5 },
		Shape::Sphere { radius: f32::NAN },
		Shape::Box {
			half_extents: Vec3::new(1.0, 0.0, 1.0),
		},
		Shape::Box {
			half_extents: Vec3::new(1.0, -0.1, 1.0),
		},
		Shape::Capsule {
			radius: 0.0,
			height: 1.0,
		},
		Shape::Capsule {
			radius: 0.2,
			height: -0.1,
		},
		Shape::Cylinder {
			radius: 0.2,
			half_height: 0.0,
		},
		Shape::Cone {
			radius: 0.0,
			height: 1.0,
		},
		Shape::convex_hull(Vec::new()),
		Shape::convex_hull(vec![Vec3::new(f32::NAN, 0.0, 0.0)]),
		Shape::Triangle(Triangle::new(Vec3::ZERO, Vec3::new(f32::INFINITY, 0.0, 0.0), Vec3::Y)),
		Shape::compound(Vec::new()),
	];

	for shape in bad_shapes {
		let res = world.create_body(BodyDesc {
			shape,
			..Default::default()
		});
		assert!(matches!(res, Err(PhysicsError::DegenerateGeometry)));
	}

	assert!(matches!(
		StaticMeshData::new(&[Vec3::new(f32::NAN, 0.0, 0.0)], &[0, 0, 0]),
		Err(PhysicsError::DegenerateGeometry)
	));
	assert!(matches!(
		StaticMeshData::new(&[Vec3::ZERO, Vec3::X, Vec3::Y], &[0, 1, 99]),
		Err(PhysicsError::InvalidValue(_))
	));

	let body = add_dynamic_box(&mut world, Vec3::ZERO, Vec3::splat(0.5), 1.0);
	assert!(matches!(
		world.body_mut(body).unwrap().set_local_inertia(Mat3::ZERO),
		Err(PhysicsError::SingularInertiaTensor)
	));
}

#[test]
fn extreme_mass_ratio_and_lock_axis_all() {
	let mut world = PhysicsWorld::new();
	world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));

	add_static_box(&mut world, Vec3::new(0.0, -1.0, 0.0), Vec3::new(10.0, 1.0, 10.0));
	let light = add_dynamic_box(&mut world, Vec3::new(0.0, 0.5, 0.0), Vec3::splat(0.5), 0.01);
	let heavy = add_dynamic_box(&mut world, Vec3::new(0.0, 1.6, 0.0), Vec3::splat(0.5), 10_000.0);

	let initial_locked_pose = Pose::new(Vec3::new(10.0, 2.0, -0.5), Quat::from_rotation_y(FRAC_PI_4).normalize());
	let locked = world
		.create_body(BodyDesc {
			pose: initial_locked_pose,
			shape: Shape::Box {
				half_extents: Vec3::splat(0.5),
			},
			body_type: BodyType::Dynamic,
			mass: 2.0,
			locked_axes: LockAxis::ALL,
			..Default::default()
		})
		.unwrap();
	world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(7.5, 2.0, -0.5)),
			shape: Shape::Sphere { radius: 0.4 },
			mass: 50.0,
			linear_velocity: Vec3::new(30.0, 0.0, 0.0),
			..Default::default()
		})
		.unwrap();
	{
		let mut lm = world.body_mut(locked).unwrap();
		lm.apply_force(Vec3::new(500.0, -500.0, 250.0)).unwrap();
		lm.apply_torque(Vec3::new(100.0, 200.0, -300.0)).unwrap();
		lm.apply_linear_impulse(Vec3::new(10.0, 20.0, 30.0)).unwrap();
		lm.apply_angular_impulse(Vec3::new(5.0, -5.0, 10.0)).unwrap();
	}

	for _ in 0..60 {
		world.step(DT);
	}

	for h in [light, heavy] {
		let v = world.body(h).unwrap();
		assert!(v.pose.position.is_finite() && v.motion.linear_velocity.is_finite());
		assert!(v.pose.position.y > -2.0 && v.pose.position.length() < 50.0);
	}
	let lv = world.body(locked).unwrap();
	assert_eq!(lv.pose.position, initial_locked_pose.position);
	assert_eq!(lv.pose.orientation, initial_locked_pose.orientation);
	assert_eq!(lv.motion.linear_velocity, Vec3::ZERO);
	assert_eq!(lv.motion.angular_velocity, Vec3::ZERO);
}

#[test]
fn hierarchy_cycle_detection_and_capacity_reclaim() {
	let mut world = PhysicsWorld::new();
	world.set_max_body_capacity(Some(3));

	let a = add_dynamic_box(&mut world, Vec3::ZERO, Vec3::splat(0.5), 1.0);
	let b = add_dynamic_box(&mut world, Vec3::new(2.0, 0.0, 0.0), Vec3::splat(0.5), 1.0);
	let c = add_dynamic_box(&mut world, Vec3::new(4.0, 0.0, 0.0), Vec3::splat(0.5), 1.0);

	assert_eq!(
		world.create_body(BodyDesc::default()),
		Err(PhysicsError::CapacityExceeded)
	);

	assert_eq!(
		world
			.body_mut(a)
			.unwrap()
			.set_parent(Some(a), Vec3::ZERO, Quat::IDENTITY),
		Err(PhysicsError::CycleDetected)
	);
	world
		.body_mut(b)
		.unwrap()
		.set_parent(Some(a), Vec3::X, Quat::IDENTITY)
		.unwrap();
	world
		.body_mut(c)
		.unwrap()
		.set_parent(Some(b), Vec3::X, Quat::IDENTITY)
		.unwrap();
	assert_eq!(
		world.body_mut(a).unwrap().set_parent(Some(c), Vec3::X, Quat::IDENTITY),
		Err(PhysicsError::CycleDetected)
	);

	let ghost = BodyHandle::default();
	assert_eq!(
		world
			.body_mut(a)
			.unwrap()
			.set_parent(Some(ghost), Vec3::ZERO, Quat::IDENTITY),
		Err(PhysicsError::BodyNotFound)
	);

	world.destroy_body(c).unwrap();
	assert!(!world.is_body_alive(c));
	let replacement = add_dynamic_sphere(&mut world, Vec3::new(6.0, 0.0, 0.0), 0.5, 1.0);
	assert!(world.is_body_alive(replacement));
	assert_eq!(world.body_count(), 3);
}

#[test]
fn invalid_joint_handles_mismatched_kinds_and_limit_boundaries() {
	let mut world = PhysicsWorld::new();
	let a = add_dynamic_box(&mut world, Vec3::ZERO, Vec3::splat(0.5), 1.0);
	let b = add_dynamic_box(&mut world, Vec3::new(2.0, 0.0, 0.0), Vec3::splat(0.5), 1.0);
	let ghost_body = BodyHandle::default();
	let ghost_joint = JointHandle::default();

	assert_eq!(
		world.create_joint(JointDesc::distance(a, a, 1.0)),
		Err(PhysicsError::InvalidValue("joint cannot connect a body to itself"))
	);
	assert_eq!(
		world.create_joint(JointDesc::distance(a, ghost_body, 1.0)),
		Err(PhysicsError::BodyNotFound)
	);
	assert_eq!(world.joint(ghost_joint), Err(PhysicsError::JointNotFound));
	assert_eq!(world.destroy_joint(ghost_joint), Err(PhysicsError::JointNotFound));

	let dist_jh = world.create_joint(JointDesc::distance(a, b, 2.0)).unwrap();
	{
		let mut jm = world.joint_mut(dist_jh).unwrap();
		assert!(matches!(
			jm.set_revolute_limits(true, -0.5, 0.5),
			Err(PhysicsError::InvalidValue(_))
		));
		assert!(matches!(
			jm.set_prismatic_motor(true, 1.0, 10.0),
			Err(PhysicsError::InvalidValue(_))
		));
		assert!(matches!(
			jm.set_spring_frequency_and_damping(2.0, 0.5, 1.0),
			Err(PhysicsError::InvalidValue(_))
		));
	}

	// Reversed revolute limits normalize & clamp both ends
	let rev_anchor = add_static_box(&mut world, Vec3::new(0.0, 5.0, 0.0), Vec3::splat(0.25));
	let arm = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.5, 5.0, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::new(0.5, 0.1, 0.1),
			},
			mass: 1.0,
			linear_damping: 0.0,
			angular_damping: 0.0,
			..Default::default()
		})
		.unwrap();
	let rev_jh = world
		.create_joint(
			JointDesc::revolute(rev_anchor, arm, Vec3::Z, Vec3::Z)
				.with_anchors(Vec3::ZERO, Vec3::new(-0.5, 0.0, 0.0))
				.with_collide_connected(false)
				.with_limits(0.5, -0.5)
				.with_motor(6.0, 50.0),
		)
		.unwrap();
	for _ in 0..60 {
		world.step(DT);
	}
	let upper = signed_angle_around_axis(world.body(arm).unwrap().pose.orientation, Vec3::Z);
	assert!(upper > 0.25 && upper <= 0.65, "upper={upper}");

	world
		.joint_mut(rev_jh)
		.unwrap()
		.set_revolute_motor(true, -6.0, 50.0)
		.unwrap();
	for _ in 0..90 {
		world.step(DT);
	}
	let lower = signed_angle_around_axis(world.body(arm).unwrap().pose.orientation, Vec3::Z);
	assert!((-0.65..-0.25).contains(&lower), "lower={lower}");

	// Prismatic limits min/max clamping
	let p_anchor = add_static_box(&mut world, Vec3::new(10.0, 5.0, 0.0), Vec3::splat(0.25));
	let slider = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(10.0, 5.0, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.25),
			},
			linear_damping: 0.0,
			angular_damping: 0.0,
			..Default::default()
		})
		.unwrap();
	let p_jh = world
		.create_joint(
			JointDesc::prismatic(p_anchor, slider, Vec3::X)
				.with_collide_connected(false)
				.with_limits(-0.5, 0.5)
				.with_motor(5.0, 50.0),
		)
		.unwrap();
	for _ in 0..60 {
		world.step(DT);
	}
	let max_dx = world.body(slider).unwrap().pose.position.x - 10.0;
	assert!(max_dx > 0.3 && max_dx <= 0.65, "max_dx={max_dx}");
	world
		.joint_mut(p_jh)
		.unwrap()
		.set_prismatic_motor(true, -5.0, 50.0)
		.unwrap();
	for _ in 0..90 {
		world.step(DT);
	}
	let min_dx = world.body(slider).unwrap().pose.position.x - 10.0;
	assert!((-0.65..-0.3).contains(&min_dx), "min_dx={min_dx}");
}

#[test]
fn query_and_filter_edge_cases_and_trigger_cleanup() {
	let mut world = PhysicsWorld::new();
	let b1 = add_static_box(&mut world, Vec3::ZERO, Vec3::ONE);
	let b2 = add_static_box(&mut world, Vec3::new(0.0, 0.0, 5.0), Vec3::ONE);
	world.body_mut(b2).unwrap().set_filter(CollisionFilter {
		layer: 1 << 31,
		mask: u32::MAX,
	});

	assert!(world.raycast(Vec3::ZERO, Vec3::ZERO, 10.0, u32::MAX).is_none());
	assert!(world.raycast(Vec3::ZERO, Vec3::Z, 0.0, u32::MAX).is_none());
	assert!(world.raycast(Vec3::ZERO, Vec3::Z, f32::NAN, u32::MAX).is_none());
	assert!(world.raycast(Vec3::new(0.0, 0.0, -5.0), Vec3::Z, 20.0, 0).is_none());
	assert!(world.overlap_sphere(Vec3::ZERO, 0.0, u32::MAX).is_empty());
	assert!(
		world
			.overlap_box(Vec3::ZERO, Vec3::splat(10.0), Quat::IDENTITY, 0)
			.is_empty()
	);

	let hits = world.raycast_all(Vec3::new(0.0, 0.0, -5.0), Vec3::Z, 20.0, 1 << 31);
	assert_eq!(hits.len(), 1);
	assert_eq!(hits[0].body, Some(b2));
	assert_ne!(hits[0].body, Some(b1));

	// Start-overlapping sweep returns fraction 0
	let overlap_hit = world
		.sweep_shape(
			&Shape::Sphere { radius: 1.0 },
			&Pose::from_position(Vec3::new(0.0, 0.0, 4.5)),
			Vec3::Z,
			5.0,
			u32::MAX,
		)
		.expect("start overlap sweep hit");
	assert_eq!(overlap_hit.body, Some(b2));
	assert_eq!(overlap_hit.fraction, 0.0);

	// Empty BVH query and AABB exact touch
	let bvh: DynamicBvh<u32> = DynamicBvh::new();
	let mut count = 0usize;
	bvh.query_ray(&Ray::try_new(Vec3::ZERO, Vec3::X, 100.0).unwrap(), |_| count += 1);
	assert_eq!(count, 0);
	let a = Aabb::new(Vec3::ZERO, Vec3::ONE);
	assert!(a.intersects(&Aabb::new(Vec3::new(1.0, 0.0, 0.0), Vec3::new(2.0, 1.0, 1.0))));
	assert!(!a.intersects(&Aabb::new(Vec3::new(1.0001, 0.0, 0.0), Vec3::new(2.0, 1.0, 1.0))));

	// Trigger cleanup on destroy_body
	let mut trig_world = PhysicsWorld::new();
	let _trig = trig_world
		.create_body(BodyDesc {
			pose: Pose::IDENTITY,
			shape: Shape::Box {
				half_extents: Vec3::ONE,
			},
			body_type: BodyType::Static,
			is_trigger: true,
			..Default::default()
		})
		.unwrap();
	let mover = add_dynamic_sphere(&mut trig_world, Vec3::ZERO, 0.5, 1.0);
	trig_world.step(DT);
	assert!(
		trig_world
			.last_collision_events()
			.iter()
			.any(|e| matches!(e, CollisionEvent::TriggerEnter { .. }))
	);
	assert!(!trig_world.manifolds().is_empty());
	trig_world.destroy_body(mover).unwrap();
	assert!(trig_world.manifolds().is_empty());
}

#[test]
fn step_edge_cases_rotational_ccd_and_error_isolation() {
	let mut world = PhysicsWorld::new();
	world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
	let b = add_dynamic_box(&mut world, Vec3::new(0.0, 10.0, 0.0), Vec3::splat(0.5), 1.0);
	world.step(0.0);
	world.step(-0.5);
	world.step(f32::NAN);
	assert_eq!(world.body(b).unwrap().pose.position, Vec3::new(0.0, 10.0, 0.0));
	for _ in 0..3 {
		world.step(0.005);
		assert_eq!(world.body(b).unwrap().pose.position, Vec3::new(0.0, 10.0, 0.0));
	}
	world.step(0.005);
	assert!(world.body(b).unwrap().pose.position.y < 10.0);

	// Rotational CCD enabled vs disabled
	let run_spin = |use_ccd: bool| -> (f32, bool) {
		let mut w = PhysicsWorld::new();
		add_static_box(&mut w, Vec3::new(0.85, 0.0, 0.0), Vec3::new(0.04, 2.0, 2.0));
		let rod = w
			.create_body(BodyDesc {
				pose: Pose::new(Vec3::ZERO, Quat::from_rotation_y(FRAC_PI_2)),
				shape: Shape::Box {
					half_extents: Vec3::new(1.0, 0.05, 0.05),
				},
				mass: 1.0,
				linear_damping: 0.0,
				angular_damping: 0.0,
				gravity_scale: 0.0,
				angular_velocity: Vec3::new(0.0, 200.0, 0.0),
				use_ccd,
				..Default::default()
			})
			.unwrap();
		w.step(DT);
		let v = w.body(rod).unwrap();
		(v.motion.angular_velocity.y, v.state.is_ccd_integrated())
	};
	let (wy_off, flag_off) = run_spin(false);
	let (wy_on, flag_on) = run_spin(true);
	assert!(!flag_off && (wy_off - 200.0).abs() < 1e-2);
	assert!(flag_on || wy_on < 199.0);

	// Invalid errors do not perturb determinism
	let setup = || -> (PhysicsWorld, BodyHandle) {
		let mut w = world_with_threads(1);
		w.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
		add_static_box(&mut w, Vec3::new(0.0, -0.5, 0.0), Vec3::new(10.0, 0.5, 10.0));
		let body = add_dynamic_box(&mut w, Vec3::new(0.0, 2.0, 0.0), Vec3::splat(0.5), 2.0);
		(w, body)
	};
	let (mut w_clean, _) = setup();
	let (mut w_err, b_err) = setup();
	assert!(
		w_err
			.create_body(BodyDesc {
				mass: -5.0,
				..Default::default()
			})
			.is_err()
	);
	assert!(
		w_err
			.body_mut(b_err)
			.unwrap()
			.set_position(Vec3::new(f32::NAN, 0.0, 0.0))
			.is_err()
	);
	assert!(w_err.destroy_body(BodyHandle::default()).is_err());
	assert!(w_err.create_joint(JointDesc::distance(b_err, b_err, 1.0)).is_err());

	for _ in 0..20 {
		w_clean.step(DT);
		w_err.step(DT);
	}
	assert_worlds_bit_identical(&w_clean, &w_err);
}
