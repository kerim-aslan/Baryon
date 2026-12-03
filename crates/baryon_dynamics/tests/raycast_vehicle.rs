// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

//! Integration tests for [`RaycastVehicle`] suspension, tire friction, steering, anti-roll bars,
//! sphere-sweep mode, dynamic ground reactions, validation, determinism, and serde round-trips.

use baryon_collision::{HeightfieldData, Shape};
use baryon_core::{BodyType, PhysicsError};
use baryon_dynamics::{
	AntiRollBarDesc, BodyDesc, JointDesc, PhysicsWorld, RaycastVehicle, RaycastVehicleDesc, VehicleControl,
	WheelCastMode, WheelDesc,
};
use baryon_math::{Pose, Vec3};
use std::sync::Arc;

fn add_floor(world: &mut PhysicsWorld, half_w: f32, friction: f32) -> baryon_core::BodyHandle {
	world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, -0.5, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::new(half_w, 0.5, half_w),
			},
			body_type: BodyType::Static,
			friction,
			restitution: 0.0,
			..Default::default()
		})
		.unwrap()
}

fn spawn_car(world: &mut PhysicsWorld, pos: Vec3, mass: f32) -> RaycastVehicle {
	let chassis = world
		.create_body(BodyDesc {
			pose: Pose::from_position(pos),
			shape: Shape::Box {
				half_extents: Vec3::new(2.0, 0.35, 0.9),
			},
			mass,
			friction: 0.4,
			linear_damping: 0.02,
			angular_damping: 0.05,
			..Default::default()
		})
		.unwrap();
	RaycastVehicle::new(RaycastVehicleDesc::four_wheel_car(chassis)).unwrap()
}

#[test]
fn vehicle_settles_at_hooke_equilibrium_and_excludes_chassis() {
	let mut world = PhysicsWorld::new();
	world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
	add_floor(&mut world, 50.0, 0.8);

	let mass = 1300.0;
	let mut vehicle = spawn_car(&mut world, Vec3::new(0.0, 1.0, 0.0), mass);

	let dt = 1.0 / 60.0;
	for _ in 0..240 {
		vehicle.step(&mut world, dt).unwrap();
		world.step(dt);
	}

	assert_eq!(vehicle.grounded_wheels(), 4);
	for ws in vehicle.wheel_states() {
		assert_ne!(ws.ground_body, Some(vehicle.chassis()));
	}

	let expected_comp = (mass * 9.81) / (4.0 * vehicle.wheels()[0].suspension_stiffness);
	let avg_comp: f32 = vehicle.wheel_states().iter().map(|w| w.compression).sum::<f32>() / 4.0;
	assert!(
		(avg_comp - expected_comp).abs() < 0.015,
		"expected compression ~{expected_comp:.4} m, got {avg_comp:.4} m"
	);

	let view = world.body(vehicle.chassis()).unwrap();
	assert!(view.motion.linear_velocity.length() < 0.05);
	assert!(view.pose.position.z.abs() < 0.02);
}

#[test]
fn throttle_accelerates_brake_stops_and_reverse_works() {
	let mut world = PhysicsWorld::new();
	world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
	add_floor(&mut world, 250.0, 0.85);

	let mut desc = RaycastVehicleDesc::four_wheel_car(
		world
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(0.0, 0.9, 0.0)),
				shape: Shape::Box {
					half_extents: Vec3::new(2.0, 0.35, 0.9),
				},
				mass: 1300.0,
				linear_damping: 0.02,
				angular_damping: 0.05,
				..Default::default()
			})
			.unwrap(),
	);
	desc.max_speed = 25.0;
	let mut vehicle = RaycastVehicle::new(desc).unwrap();

	let dt = 1.0 / 60.0;
	for _ in 0..30 {
		vehicle.step(&mut world, dt).unwrap();
		world.step(dt);
	}

	// Accelerate at full throttle
	vehicle.set_control(VehicleControl {
		throttle: 1.0,
		..Default::default()
	});
	for _ in 0..300 {
		vehicle.step(&mut world, dt).unwrap();
		world.step(dt);
	}

	let top_speed = vehicle.forward_speed();
	assert!(
		top_speed > 15.0,
		"expected strong forward acceleration, got {top_speed}"
	);
	assert!(
		top_speed <= 25.5,
		"top-speed governor should limit speed near 25 m/s, got {top_speed}"
	);

	// Apply service brake cleanly to rest without reversing
	vehicle.set_control(VehicleControl {
		brake: 1.0,
		..Default::default()
	});
	for _ in 0..240 {
		vehicle.step(&mut world, dt).unwrap();
		world.step(dt);
	}
	assert!(
		vehicle.forward_speed().abs() < 0.15,
		"brake must stop vehicle cleanly without reversing, got {}",
		vehicle.forward_speed()
	);

	// Reverse throttle
	vehicle.set_control(VehicleControl {
		throttle: -1.0,
		..Default::default()
	});
	for _ in 0..120 {
		vehicle.step(&mut world, dt).unwrap();
		world.step(dt);
	}
	assert!(
		vehicle.forward_speed() < -4.0,
		"reverse throttle should drive backward, got {}",
		vehicle.forward_speed()
	);
}

#[test]
fn steering_turns_vehicle_left_and_right() {
	let run_steer = |steer: f32| -> (f32, Vec3) {
		let mut world = PhysicsWorld::new();
		world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
		add_floor(&mut world, 200.0, 0.9);
		let mut vehicle = spawn_car(&mut world, Vec3::new(0.0, 0.9, 0.0), 1300.0);

		let dt = 1.0 / 60.0;
		for _ in 0..20 {
			vehicle.step(&mut world, dt).unwrap();
			world.step(dt);
		}
		vehicle.set_control(VehicleControl {
			throttle: 0.75,
			steer,
			..Default::default()
		});
		for _ in 0..180 {
			vehicle.step(&mut world, dt).unwrap();
			world.step(dt);
		}
		let v = world.body(vehicle.chassis()).unwrap();
		let fwd = v.pose.transform_vector(Vec3::X);
		(v.pose.position.z, fwd)
	};

	let (z_left, fwd_left) = run_steer(0.7);
	let (z_right, fwd_right) = run_steer(-0.7);

	// +Y up with +X forward => +1 steer rotates around +Y -> -Z (left)
	assert!(
		z_left < -4.0 && fwd_left.z < -0.2,
		"left turn failed: z={z_left}, fwd={fwd_left:?}"
	);
	assert!(
		z_right > 4.0 && fwd_right.z > 0.2,
		"right turn failed: z={z_right}, fwd={fwd_right:?}"
	);
}

#[test]
fn anti_roll_bar_reduces_body_roll_during_cornering() {
	let measure_peak_roll = |arb_stiffness: f32| -> f32 {
		let mut world = PhysicsWorld::new();
		world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
		add_floor(&mut world, 250.0, 1.0);

		let chassis = world
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(0.0, 0.95, 0.0)),
				shape: Shape::Box {
					half_extents: Vec3::new(2.0, 0.35, 0.9),
				},
				mass: 1300.0,
				linear_damping: 0.01,
				angular_damping: 0.02,
				..Default::default()
			})
			.unwrap();
		let mut desc = RaycastVehicleDesc::four_wheel_car(chassis);
		for w in &mut desc.wheels {
			w.roll_influence = 0.85;
			w.suspension_stiffness = 24_000.0;
		}
		desc.anti_roll_bars = vec![
			AntiRollBarDesc {
				left_wheel: 0,
				right_wheel: 1,
				stiffness: arb_stiffness,
			},
			AntiRollBarDesc {
				left_wheel: 2,
				right_wheel: 3,
				stiffness: arb_stiffness,
			},
		];
		let mut vehicle = RaycastVehicle::new(desc).unwrap();

		let dt = 1.0 / 60.0;
		vehicle.set_control(VehicleControl {
			throttle: 0.75,
			..Default::default()
		});
		for _ in 0..75 {
			vehicle.step(&mut world, dt).unwrap();
			world.step(dt);
		}
		vehicle.set_control(VehicleControl {
			throttle: 0.4,
			steer: 0.45,
			..Default::default()
		});
		let mut max_roll = 0.0_f32;
		for _ in 0..90 {
			vehicle.step(&mut world, dt).unwrap();
			world.step(dt);
			let view = world.body(chassis).unwrap();
			let right = view.pose.transform_vector(Vec3::Z);
			max_roll = max_roll.max(right.y.abs());
		}
		assert!(max_roll < 0.5, "car should corner without rolling over, got {max_roll}");
		max_roll
	};

	let roll_no_arb = measure_peak_roll(0.0);
	let roll_with_arb = measure_peak_roll(18_000.0);
	assert!(
		roll_with_arb < roll_no_arb * 0.85,
		"anti-roll bar must measurably reduce body roll: without={roll_no_arb:.4}, with={roll_with_arb:.4}"
	);
}

#[test]
fn compression_and_rebound_damping_asymmetry() {
	let measure_force = |vel_y: f32, comp_damping: f32, reb_damping: f32| -> f32 {
		let mut world = PhysicsWorld::new();
		world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
		add_floor(&mut world, 40.0, 0.8);

		let chassis = world
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(0.0, 0.82, 0.0)),
				shape: Shape::Box {
					half_extents: Vec3::new(2.0, 0.35, 0.9),
				},
				mass: 1300.0,
				linear_velocity: Vec3::new(0.0, vel_y, 0.0),
				..Default::default()
			})
			.unwrap();
		let mut desc = RaycastVehicleDesc::four_wheel_car(chassis);
		for w in &mut desc.wheels {
			w.compression_damping = comp_damping;
			w.rebound_damping = reb_damping;
		}
		let mut vehicle = RaycastVehicle::new(desc).unwrap();
		vehicle.step(&mut world, 1.0 / 60.0).unwrap();
		vehicle.wheel_states()[0].suspension_force
	};

	let comp_low = measure_force(-1.5, 500.0, 6_000.0);
	let comp_high = measure_force(-1.5, 6_000.0, 500.0);
	assert!(
		comp_high > comp_low + 1000.0,
		"higher compression damping should resist compression harder: low={comp_low:.1}, high={comp_high:.1}"
	);

	let reb_low = measure_force(1.5, 6_000.0, 500.0);
	let reb_high = measure_force(1.5, 500.0, 6_000.0);
	assert!(
		reb_low > reb_high + 1000.0,
		"higher rebound damping should reduce suspension force during extension: low={reb_low:.1}, high={reb_high:.1}"
	);
}

#[test]
fn sphere_sweep_and_raycast_traverse_bumps_and_heightfield() {
	for mode in [WheelCastMode::Raycast, WheelCastMode::SphereSweep] {
		let mut world = PhysicsWorld::new();
		world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));

		let nx = 36_usize;
		let nz = 12_usize;
		let mut heights = Vec::with_capacity(nx * nz);
		for iz in 0..nz {
			for ix in 0..nx {
				let x = ix as f32 * 2.5;
				let h = if ix > 6 { ((x - 15.0) * 0.22).sin() * 0.55 } else { 0.0 };
				let _ = iz;
				heights.push(h);
			}
		}
		let hf = HeightfieldData::new(nx, nz, 2.5, heights, true);
		world
			.create_body(BodyDesc {
				pose: Pose::IDENTITY,
				shape: Shape::Heightfield(Arc::new(hf)),
				body_type: BodyType::Static,
				friction: 0.85,
				..Default::default()
			})
			.unwrap();

		// Add low speed bumps on the flat entry section
		for bx in [-22.0_f32, -18.0] {
			world
				.create_body(BodyDesc {
					pose: Pose::from_position(Vec3::new(bx, 0.06, 0.0)),
					shape: Shape::Box {
						half_extents: Vec3::new(0.25, 0.06, 4.0),
					},
					body_type: BodyType::Static,
					friction: 0.85,
					..Default::default()
				})
				.unwrap();
		}

		let mut vehicle = spawn_car(&mut world, Vec3::new(-30.0, 1.0, 0.0), 1300.0);
		vehicle.set_wheel_cast_mode(mode);
		vehicle.set_control(VehicleControl {
			throttle: 0.65,
			..Default::default()
		});

		let dt = 1.0 / 60.0;
		for _ in 0..300 {
			vehicle.step(&mut world, dt).unwrap();
			world.step(dt);
		}

		let view = world.body(vehicle.chassis()).unwrap();
		let up = view.pose.transform_vector(Vec3::Y);
		assert!(
			view.pose.position.x > 5.0,
			"{mode:?} should traverse bumps and heightfield hills, x={}",
			view.pose.position.x
		);
		assert!(up.y > 0.7, "{mode:?} should stay upright, up={up:?}");
		assert!(vehicle.grounded_wheels() >= 2);
	}
}

#[test]
fn surface_friction_and_handbrake_affect_grip() {
	let accel_on_surface = |friction: f32| -> f32 {
		let mut world = PhysicsWorld::new();
		world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
		add_floor(&mut world, 150.0, friction);
		let mut vehicle = spawn_car(&mut world, Vec3::new(0.0, 0.9, 0.0), 1300.0);
		let dt = 1.0 / 60.0;
		for _ in 0..20 {
			vehicle.step(&mut world, dt).unwrap();
			world.step(dt);
		}
		vehicle.set_control(VehicleControl {
			throttle: 1.0,
			..Default::default()
		});
		for _ in 0..90 {
			vehicle.step(&mut world, dt).unwrap();
			world.step(dt);
		}
		vehicle.forward_speed()
	};

	let speed_tarmac = accel_on_surface(0.95);
	let speed_ice = accel_on_surface(0.05);
	assert!(
		speed_tarmac > speed_ice * 3.0,
		"tarmac ({speed_tarmac:.2}) must accelerate far faster than ice ({speed_ice:.2})"
	);

	// Handbrake drift increases yaw rate / rear lateral slip compared to clean turn
	let measure_turn_yaw = |use_handbrake: bool| -> f32 {
		let mut world = PhysicsWorld::new();
		world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
		add_floor(&mut world, 200.0, 0.85);
		let mut vehicle = spawn_car(&mut world, Vec3::new(0.0, 0.9, 0.0), 1300.0);
		let dt = 1.0 / 60.0;
		vehicle.set_control(VehicleControl {
			throttle: 1.0,
			..Default::default()
		});
		for _ in 0..100 {
			vehicle.step(&mut world, dt).unwrap();
			world.step(dt);
		}
		vehicle.set_control(VehicleControl {
			throttle: 0.2,
			steer: 0.9,
			handbrake: if use_handbrake { 1.0 } else { 0.0 },
			..Default::default()
		});
		for _ in 0..60 {
			vehicle.step(&mut world, dt).unwrap();
			world.step(dt);
		}
		world.body(vehicle.chassis()).unwrap().motion.angular_velocity.y.abs()
	};

	let yaw_normal = measure_turn_yaw(false);
	let yaw_handbrake = measure_turn_yaw(true);
	assert!(
		yaw_handbrake > yaw_normal * 1.15,
		"handbrake should induce stronger oversteer yaw rate: normal={yaw_normal:.3}, hb={yaw_handbrake:.3}"
	);
}

#[test]
fn dynamic_ground_receives_newton_third_law_reaction() {
	let mut world = PhysicsWorld::new();
	world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));

	let anchor = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, -5.0, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.5),
			},
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();

	let platform = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, -0.5, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::new(6.0, 0.5, 4.0),
			},
			mass: 800.0,
			..Default::default()
		})
		.unwrap();
	world
		.create_joint(JointDesc::spring(anchor, platform, 4.5, 45_000.0, 4_000.0))
		.unwrap();

	let mut vehicle = spawn_car(&mut world, Vec3::new(0.0, 0.85, 0.0), 1300.0);
	let dt = 1.0 / 60.0;
	for _ in 0..90 {
		vehicle.step(&mut world, dt).unwrap();
		world.step(dt);
	}

	let platform_y = world.body(platform).unwrap().pose.position.y;
	assert!(
		platform_y < -0.75,
		"dynamic platform must sink under vehicle reaction force, got y={platform_y}"
	);
}

#[test]
fn vehicle_determinism_and_validation_errors() {
	let run_sim = || -> (Vec3, Vec<f32>) {
		let mut world = PhysicsWorld::new();
		world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
		add_floor(&mut world, 100.0, 0.85);
		let mut vehicle = spawn_car(&mut world, Vec3::new(0.0, 1.0, 0.0), 1300.0);
		vehicle.set_control(VehicleControl {
			throttle: 0.85,
			steer: 0.35,
			..Default::default()
		});
		let dt = 1.0 / 60.0;
		for _ in 0..120 {
			vehicle.step(&mut world, dt).unwrap();
			world.step(dt);
		}
		let pos = world.body(vehicle.chassis()).unwrap().pose.position;
		let comps = vehicle.wheel_states().iter().map(|w| w.compression).collect();
		(pos, comps)
	};

	let (p1, c1) = run_sim();
	let (p2, c2) = run_sim();
	assert_eq!(p1, p2);
	assert_eq!(c1, c2);

	// Validation errors
	let mut world = PhysicsWorld::new();
	let static_body = add_floor(&mut world, 10.0, 0.8);
	let mut bad_desc = RaycastVehicleDesc::four_wheel_car(static_body);
	bad_desc.wheels.clear();
	assert!(matches!(
		RaycastVehicle::new(bad_desc),
		Err(PhysicsError::InvalidValue(_))
	));

	let mut parallel_basis = RaycastVehicleDesc::four_wheel_car(static_body);
	parallel_basis.local_forward = Vec3::Y;
	assert!(matches!(
		RaycastVehicle::new(parallel_basis),
		Err(PhysicsError::InvalidValue(_))
	));

	let mut bad_arb = RaycastVehicleDesc::four_wheel_car(static_body);
	bad_arb.anti_roll_bars.push(AntiRollBarDesc {
		left_wheel: 0,
		right_wheel: 0,
		stiffness: 1000.0,
	});
	assert!(matches!(
		RaycastVehicle::new(bad_arb),
		Err(PhysicsError::InvalidValue(_))
	));

	let mut bad_wheel = RaycastVehicleDesc::four_wheel_car(static_body);
	bad_wheel.wheels[0] = WheelDesc {
		radius: -0.2,
		..WheelDesc::default()
	};
	assert!(matches!(
		RaycastVehicle::new(bad_wheel),
		Err(PhysicsError::InvalidValue(_))
	));

	// Non-dynamic chassis error & bad dt
	let mut v_static = RaycastVehicle::new(RaycastVehicleDesc::four_wheel_car(static_body)).unwrap();
	assert!(matches!(
		v_static.step(&mut world, 0.0),
		Err(PhysicsError::InvalidValue(_))
	));
	assert!(matches!(
		v_static.step(&mut world, 1.0 / 60.0),
		Err(PhysicsError::InvalidValue(_))
	));

	// Destroyed chassis error
	let dyn_body = world.create_body(BodyDesc::default()).unwrap();
	let mut v_dyn = RaycastVehicle::new(RaycastVehicleDesc::four_wheel_car(dyn_body)).unwrap();
	world.destroy_body(dyn_body).unwrap();
	assert!(matches!(
		v_dyn.step(&mut world, 1.0 / 60.0),
		Err(PhysicsError::BodyNotFound)
	));
}

#[cfg(feature = "serde")]
#[test]
fn vehicle_serde_roundtrip() {
	let mut world = PhysicsWorld::new();
	let mut vehicle = spawn_car(&mut world, Vec3::new(0.0, 1.0, 0.0), 1300.0);
	vehicle.set_control(VehicleControl {
		throttle: 0.6,
		brake: 0.0,
		handbrake: 0.1,
		steer: -0.4,
	});
	let json = serde_json::to_string(&vehicle).unwrap();
	let decoded: RaycastVehicle = serde_json::from_str(&json).unwrap();
	assert_eq!(vehicle, decoded);
}

#[test]
fn sphere_sweep_on_large_ground_box_has_no_jitter() {
	let mut world = PhysicsWorld::new();
	world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
	add_floor(&mut world, 140.0, 0.88);

	let mut vehicle = spawn_car(&mut world, Vec3::new(78.0, 1.0, 6.0), 1280.0);
	vehicle.set_wheel_cast_mode(WheelCastMode::SphereSweep);

	let dt = 1.0 / 60.0;
	for _ in 0..240 {
		vehicle.step(&mut world, dt).unwrap();
		world.step(dt);
	}

	let view = world.body(vehicle.chassis()).unwrap();
	assert!(
		view.motion.linear_velocity.length() < 0.01,
		"SphereSweep must settle cleanly without jitter, got vel={:?}",
		view.motion.linear_velocity
	);
	assert!(
		view.motion.angular_velocity.length() < 0.01,
		"SphereSweep angular velocity must settle cleanly, got ang={:?}",
		view.motion.angular_velocity
	);
	for ws in vehicle.wheel_states() {
		assert!(ws.is_grounded);
		assert!(
			(ws.contact_normal - Vec3::Y).length() < 1e-4,
			"SphereSweep contact normal on flat floor must be exact +Y, got {:?}",
			ws.contact_normal
		);
	}
}
