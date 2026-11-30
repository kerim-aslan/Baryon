// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

//! Integration tests for RK4/semi-implicit integration and Newtonian laws.

use baryon_collision::{CompoundChild, Shape};
use baryon_core::{BodyType, LockAxis};
use baryon_dynamics::{BodyDesc, PhysicsWorld};
use baryon_math::{Pose, Vec3};

#[test]
fn free_fall_and_gravity_scale_match_kinematics() {
	let mut world = PhysicsWorld::new();
	let g = -9.81_f32;
	world.set_acceleration_field(Vec3::new(0.0, g, 0.0));

	let body = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 20.0, 0.0)),
			shape: Shape::Sphere { radius: 0.2 },
			linear_damping: 0.0,
			angular_damping: 0.0,
			..Default::default()
		})
		.unwrap();

	let zero_g = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(3.0, 10.0, 0.0)),
			shape: Shape::Sphere { radius: 0.2 },
			gravity_scale: 0.0,
			linear_damping: 0.0,
			..Default::default()
		})
		.unwrap();

	let inv_g = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(-3.0, 10.0, 0.0)),
			shape: Shape::Sphere { radius: 0.2 },
			gravity_scale: -0.5,
			linear_damping: 0.0,
			..Default::default()
		})
		.unwrap();

	let dt = 1.0 / 60.0;
	let steps = 60;
	for _ in 0..steps {
		world.step(dt);
	}

	let n = steps as f32;
	let expected_y = (0.5 * g * n * (n + 1.0) * dt).mul_add(dt, 20.0);
	let actual_y = world.body(body).unwrap().pose.position.y;
	assert!(
		(actual_y - expected_y).abs() < 1e-4,
		"free-fall expected {expected_y}, got {actual_y}"
	);
	assert!((world.body(body).unwrap().motion.linear_velocity.y - g).abs() < 1e-4);

	assert!((world.body(zero_g).unwrap().pose.position.y - 10.0).abs() < 1e-6);
	let expected_inv_y = (0.5 * (-0.5 * g) * n * (n + 1.0) * dt).mul_add(dt, 10.0);
	assert!((world.body(inv_g).unwrap().pose.position.y - expected_inv_y).abs() < 1e-4);
}

#[test]
fn force_and_impulse_at_point_induce_exact_linear_and_angular_change() {
	let mut world = PhysicsWorld::new();
	world.set_acceleration_field(Vec3::ZERO);

	let b = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::ZERO),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.5),
			},
			mass: 2.0,
			linear_damping: 0.0,
			angular_damping: 0.0,
			..Default::default()
		})
		.unwrap();

	world
		.body_mut(b)
		.unwrap()
		.apply_impulse_at_point(Vec3::new(0.0, 6.0, 0.0), Vec3::new(0.5, 0.0, 0.0))
		.unwrap();
	let v = world.body(b).unwrap().motion.linear_velocity;
	let w = world.body(b).unwrap().motion.angular_velocity;
	assert!((v - Vec3::new(0.0, 3.0, 0.0)).length() < 1e-5);
	assert!((w - Vec3::new(0.0, 0.0, 9.0)).length() < 1e-4);

	let b2 = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(5.0, 0.0, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.5),
			},
			locked_axes: LockAxis::LOCK_2D,
			..Default::default()
		})
		.unwrap();
	world
		.body_mut(b2)
		.unwrap()
		.apply_impulse_at_point(Vec3::new(1.0, 2.0, 5.0), Vec3::new(5.5, 0.5, 0.5))
		.unwrap();
	world.step(1.0 / 60.0);
	let v2 = world.body(b2).unwrap().motion.linear_velocity;
	let w2 = world.body(b2).unwrap().motion.angular_velocity;
	assert_eq!(v2.z, 0.0);
	assert_eq!(w2.x, 0.0);
	assert_eq!(w2.y, 0.0);
}

#[test]
fn rk4_gyroscopic_torque_conserves_angular_momentum_and_produces_dzhanibekov_flip() {
	let mut world = PhysicsWorld::new();
	world.set_acceleration_field(Vec3::ZERO);
	let mut s = *world.settings();
	s.set_gyroscopic_torque(true);
	s.set_sleeping(false);
	world.set_settings(s);

	let t_shape = Shape::compound(vec![
		CompoundChild::new(
			Shape::Box {
				half_extents: Vec3::new(1.2, 0.12, 0.12),
			},
			Pose::IDENTITY,
		),
		CompoundChild::new(
			Shape::Box {
				half_extents: Vec3::new(0.12, 0.75, 0.12),
			},
			Pose::from_position(Vec3::new(0.0, 0.75, 0.0)),
		),
	]);
	let _b = world
		.create_body(BodyDesc {
			pose: Pose::IDENTITY,
			shape: t_shape,
			mass: 3.0,
			linear_damping: 0.0,
			angular_damping: 0.0,
			use_gyroscopic_torque: true,
			angular_velocity: Vec3::new(0.15, 14.0, 0.05),
			..Default::default()
		})
		.unwrap();

	let view0 = world.iter_bodies().next().unwrap();
	let i_local = view0.mass_props.local_inertia_tensor;
	let r0 = view0.pose.orientation_matrix();
	let l0 = r0 * (i_local * (r0.transpose() * view0.motion.angular_velocity));
	let l0_mag = l0.length();
	let w0_b = r0.transpose() * view0.motion.angular_velocity;
	let e0 = 0.5 * w0_b.dot(i_local * w0_b);

	let mut flipped = false;
	for _ in 0..360 {
		world.step(1.0 / 60.0);
		let view = world.iter_bodies().next().unwrap();
		let r = view.pose.orientation_matrix();
		let w_body = r.transpose() * view.motion.angular_velocity;
		let l_world = r * (i_local * w_body);
		let l_mag_err = (l_world.length() - l0_mag).abs() / l0_mag;
		assert!(
			l_mag_err < 1e-3,
			"angular momentum magnitude drift {l_mag_err} exceeded 0.1%"
		);
		let e = 0.5 * w_body.dot(i_local * w_body);
		assert!(
			e <= e0 + 1e-4,
			"kinetic energy must not grow under RK4 gyroscopic torque: e={e}, e0={e0}"
		);
		if (view.pose.orientation * Vec3::Y).y < -0.5 {
			flipped = true;
		}
	}
	assert!(flipped, "intermediate-axis T-handle must exhibit Dzhanibekov flip");
	assert_eq!(BodyType::Dynamic, world.iter_bodies().next().unwrap().body_type());
}
