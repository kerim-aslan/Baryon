// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

//! Integration tests for polyhedral buoyancy and force fields (explosions, wind, gravity zones, radial fields).

use baryon_collision::Shape;
use baryon_core::{BodyType, CollisionFilter, PhysicsError};
use baryon_dynamics::{
	BodyDesc, BuoyancyFluid, ExplosionDesc, FieldRegion, ForceFalloff, GravityZoneDesc, PhysicsWorld,
	RadialForceFieldDesc, WindFieldDesc,
};
use baryon_math::{Aabb, Plane, Pose, Quat, Vec3};
use core::f32::consts::FRAC_PI_4;

#[test]
fn archimedes_equilibrium_and_sinking_by_density() {
	let mut world = PhysicsWorld::new();
	world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));

	// 1 m^3 wood cube (mass 500 kg -> density 500 kg/m^3 -> should float at y = 0 with 50% submerged).
	let wood = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 0.3, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.5),
			},
			mass: 500.0,
			..Default::default()
		})
		.unwrap();

	// 1 m^3 stone cube (mass 2500 kg -> density 2500 kg/m^3 -> should sink).
	let stone = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(3.0, 0.3, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.5),
			},
			mass: 2500.0,
			..Default::default()
		})
		.unwrap();

	let water = BuoyancyFluid {
		surface: Plane {
			normal: Vec3::Y,
			distance: 0.0,
		},
		density: 1000.0,
		linear_drag: 4.0,
		angular_drag: 2.0,
		..Default::default()
	};

	for _ in 0..300 {
		world.apply_buoyancy(&water).unwrap();
		world.step(1.0 / 60.0);
	}

	let wood_view = world.body(wood).unwrap();
	assert!(
		wood_view.pose.position.y.abs() < 0.03,
		"wood box should float at ~50% submersion (y=0), got y={}",
		wood_view.pose.position.y
	);
	assert!(wood_view.motion.linear_velocity.length() < 0.05);

	let stone_view = world.body(stone).unwrap();
	assert!(
		stone_view.pose.position.y < -5.0,
		"stone box should sink, got y={}",
		stone_view.pose.position.y
	);
}

#[test]
fn tilted_plank_receives_righting_torque_and_levels_out() {
	let mut world = PhysicsWorld::new();
	world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));

	// Wide plank (4 x 0.5 x 1 m -> volume = 2 m^3, mass = 1000 kg -> floats half submerged).
	let plank = world
		.create_body(BodyDesc {
			pose: Pose::new(Vec3::ZERO, Quat::from_rotation_z(FRAC_PI_4 * 0.7)),
			shape: Shape::Box {
				half_extents: Vec3::new(2.0, 0.25, 0.5),
			},
			mass: 1000.0,
			..Default::default()
		})
		.unwrap();

	let water = BuoyancyFluid {
		density: 1000.0,
		linear_drag: 3.0,
		angular_drag: 2.5,
		..Default::default()
	};

	let initial_sample = world.apply_buoyancy_to_body(plank, &water).unwrap().unwrap();
	assert!(
		initial_sample.torque.z.abs() > 50.0,
		"tilted plank must experience significant righting torque, got {:?}",
		initial_sample.torque
	);
	// Since +Z tilt puts right (+X) up and left (-X) down, CoB is at negative X,
	// so r_cb x F_buoyancy has negative Z torque (restoring toward horizontal).
	assert!(initial_sample.torque.z < 0.0);

	for _ in 0..360 {
		world.apply_buoyancy(&water).unwrap();
		world.step(1.0 / 60.0);
	}

	let up_world = world.body(plank).unwrap().pose.orientation * Vec3::Y;
	assert!(
		up_world.y > 0.99,
		"plank should level out upright, got up_world={up_world:?}"
	);
}

#[test]
fn fluid_flow_velocity_and_bounded_pool() {
	let mut world = PhysicsWorld::new();
	world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));

	let in_pool = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 0.0, 0.0)),
			shape: Shape::Sphere { radius: 0.5 },
			mass: 260.0,
			..Default::default()
		})
		.unwrap();

	let outside_pool = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(20.0, 0.0, 0.0)),
			shape: Shape::Sphere { radius: 0.5 },
			mass: 260.0,
			gravity_scale: 0.0,
			..Default::default()
		})
		.unwrap();

	let pool = BuoyancyFluid {
		density: 1000.0,
		flow_velocity: Vec3::new(3.5, 0.0, 0.0),
		linear_drag: 3.0,
		angular_drag: 1.0,
		bounds: Some(Aabb::new(Vec3::new(-5.0, -5.0, -5.0), Vec3::new(5.0, 2.0, 5.0))),
		..Default::default()
	};

	for _ in 0..90 {
		let samples = world.apply_buoyancy(&pool).unwrap();
		assert!(samples.iter().all(|s| s.body == in_pool));
		world.step(1.0 / 60.0);
	}

	let in_v = world.body(in_pool).unwrap();
	assert!(in_v.pose.position.x > 1.5, "flow should carry body downstream");
	assert!(in_v.motion.linear_velocity.x > 1.5);

	let out_v = world.body(outside_pool).unwrap();
	assert!(out_v.pose.position.distance(Vec3::new(20.0, 0.0, 0.0)) < 1e-5);
}

#[test]
fn explosion_falloff_occlusion_and_static_immunity() {
	let mut world = PhysicsWorld::new();

	let near_body = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(2.0, 0.0, 0.0)),
			shape: Shape::Sphere { radius: 0.5 },
			mass: 2.0,
			..Default::default()
		})
		.unwrap();

	let far_body = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 0.0, 5.0)),
			shape: Shape::Sphere { radius: 0.5 },
			mass: 2.0,
			..Default::default()
		})
		.unwrap();

	// Thick static wall blocking negative-X line of sight.
	let wall = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(-1.5, 0.0, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::new(0.3, 2.0, 2.0),
			},
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();

	let shielded = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(-3.0, 0.0, 0.0)),
			shape: Shape::Sphere { radius: 0.5 },
			mass: 2.0,
			..Default::default()
		})
		.unwrap();

	let affected = world
		.apply_explosion(&ExplosionDesc {
			center: Vec3::ZERO,
			radius: 8.0,
			impulse: 40.0,
			upwards_lift: 1.0,
			falloff: ForceFalloff::Linear,
			layer_mask: u32::MAX,
			occlusion_mask: u32::MAX,
		})
		.unwrap();

	assert!(affected.contains(&near_body));
	assert!(affected.contains(&far_body));
	assert!(!affected.contains(&shielded), "wall must occlude shielded body");
	assert!(!affected.contains(&wall), "static wall must not be affected");

	let v_near = world.body(near_body).unwrap().motion.linear_velocity;
	let v_far = world.body(far_body).unwrap().motion.linear_velocity;
	assert!(v_near.x > v_far.z && v_far.z > 0.0);
	assert!(v_near.y > 0.0, "upwards_lift should impart upward velocity");
	assert_eq!(world.body(shielded).unwrap().motion.linear_velocity, Vec3::ZERO);
}

#[test]
fn wind_field_gravity_zone_and_radial_force_field() {
	let mut world = PhysicsWorld::new();
	world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));

	// Wind test inside a Box region + layer mask filtering.
	let leaf = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 5.0, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.5),
			},
			mass: 1.0,
			gravity_scale: 0.0,
			filter: CollisionFilter {
				layer: 0b01,
				mask: u32::MAX,
			},
			..Default::default()
		})
		.unwrap();

	let masked_out = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 5.0, 2.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.5),
			},
			mass: 1.0,
			gravity_scale: 0.0,
			filter: CollisionFilter {
				layer: 0b10,
				mask: u32::MAX,
			},
			..Default::default()
		})
		.unwrap();

	let wind = WindFieldDesc {
		region: FieldRegion::Box {
			center: Vec3::new(0.0, 5.0, 0.0),
			half_extents: Vec3::splat(4.0),
			orientation: Quat::IDENTITY,
		},
		velocity: Vec3::new(12.0, 0.0, 0.0),
		drag_coefficient: 1.5,
		turbulence: 1.0,
		time: 0.25,
		layer_mask: 0b01,
	};

	for _ in 0..30 {
		world.apply_wind_field(&wind).unwrap();
		world.step(1.0 / 60.0);
	}
	assert!(world.body(leaf).unwrap().motion.linear_velocity.x > 2.0);
	assert_eq!(world.body(masked_out).unwrap().motion.linear_velocity, Vec3::ZERO);

	// Zero-G zone cancels world gravity for bodies inside sphere.
	let floater = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(20.0, 10.0, 0.0)),
			shape: Shape::Sphere { radius: 0.5 },
			mass: 3.0,
			..Default::default()
		})
		.unwrap();
	let zero_g = GravityZoneDesc {
		region: FieldRegion::Sphere {
			center: Vec3::new(20.0, 10.0, 0.0),
			radius: 3.0,
		},
		acceleration: Vec3::ZERO,
		override_world_gravity: true,
		layer_mask: u32::MAX,
	};

	for _ in 0..60 {
		world.apply_gravity_zone(&zero_g).unwrap();
		world.step(1.0 / 60.0);
	}
	assert!(
		(world.body(floater).unwrap().pose.position.y - 10.0).abs() < 1e-3,
		"zero-G zone should prevent falling"
	);

	// Radial attraction field (acceleration_mode: true -> light and heavy accelerate equally).
	let light = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(53.0, 0.0, 0.0)),
			shape: Shape::Sphere { radius: 0.4 },
			mass: 1.0,
			gravity_scale: 0.0,
			linear_damping: 0.0,
			..Default::default()
		})
		.unwrap();
	let heavy = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(47.0, 0.0, 0.0)),
			shape: Shape::Sphere { radius: 0.4 },
			mass: 20.0,
			gravity_scale: 0.0,
			linear_damping: 0.0,
			..Default::default()
		})
		.unwrap();

	let attractor = RadialForceFieldDesc {
		center: Vec3::new(50.0, 0.0, 0.0),
		radius: 10.0,
		strength: -15.0,
		falloff: ForceFalloff::Constant,
		acceleration_mode: true,
		layer_mask: u32::MAX,
	};
	for _ in 0..20 {
		world.apply_radial_force_field(&attractor).unwrap();
		world.step(1.0 / 60.0);
	}
	let vx_light = world.body(light).unwrap().motion.linear_velocity.x;
	let vx_heavy = world.body(heavy).unwrap().motion.linear_velocity.x;
	assert!(vx_light < -1.0 && vx_heavy > 1.0);
	assert!((vx_light.abs() - vx_heavy.abs()).abs() < 1e-3);
}

#[test]
fn validation_errors_and_bit_exact_determinism() {
	let mut world = PhysicsWorld::new();
	assert!(matches!(
		world.apply_buoyancy(&BuoyancyFluid {
			density: -1.0,
			..Default::default()
		}),
		Err(PhysicsError::InvalidValue(_))
	));
	assert!(matches!(
		world.apply_buoyancy(&BuoyancyFluid {
			surface: Plane {
				normal: Vec3::ZERO,
				distance: 0.0
			},
			..Default::default()
		}),
		Err(PhysicsError::InvalidValue(_))
	));
	assert!(matches!(
		world.apply_explosion(&ExplosionDesc {
			radius: 0.0,
			..Default::default()
		}),
		Err(PhysicsError::InvalidValue(_))
	));
	assert!(matches!(
		world.apply_wind_field(&WindFieldDesc {
			drag_coefficient: -0.5,
			..Default::default()
		}),
		Err(PhysicsError::InvalidValue(_))
	));
	assert!(matches!(
		world.apply_gravity_zone(&GravityZoneDesc {
			acceleration: Vec3::new(f32::NAN, 0.0, 0.0),
			..Default::default()
		}),
		Err(PhysicsError::InvalidValue(_))
	));
	assert!(matches!(
		world.apply_radial_force_field(&RadialForceFieldDesc {
			radius: -2.0,
			..Default::default()
		}),
		Err(PhysicsError::InvalidValue(_))
	));

	let run_sim = || {
		let mut w = PhysicsWorld::new();
		w.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
		let b1 = w
			.create_body(BodyDesc {
				pose: Pose::new(Vec3::new(0.0, 0.4, 0.0), Quat::from_rotation_z(0.35)),
				shape: Shape::Box {
					half_extents: Vec3::new(0.8, 0.4, 0.5),
				},
				mass: 400.0,
				..Default::default()
			})
			.unwrap();
		let b2 = w
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(2.0, 0.2, 0.0)),
				shape: Shape::Sphere { radius: 0.5 },
				mass: 150.0,
				..Default::default()
			})
			.unwrap();

		let fluid = BuoyancyFluid {
			flow_velocity: Vec3::new(1.5, 0.0, 0.4),
			..Default::default()
		};
		let wind = WindFieldDesc {
			velocity: Vec3::new(-2.0, 0.0, 1.0),
			turbulence: 0.5,
			..Default::default()
		};
		for step_idx in 0..60 {
			let mut w_step = wind;
			w_step.time = step_idx as f32 * (1.0 / 60.0);
			w.apply_buoyancy(&fluid).unwrap();
			w.apply_wind_field(&w_step).unwrap();
			if step_idx == 20 {
				w.apply_explosion(&ExplosionDesc {
					center: Vec3::new(1.0, -0.5, 0.0),
					radius: 5.0,
					impulse: 25.0,
					..Default::default()
				})
				.unwrap();
			}
			w.step(1.0 / 60.0);
		}
		(
			*w.body(b1).unwrap().pose,
			w.body(b1).unwrap().motion.linear_velocity,
			*w.body(b2).unwrap().pose,
			w.body(b2).unwrap().motion.linear_velocity,
		)
	};

	let (p1a, v1a, p2a, v2a) = run_sim();
	let (p1b, v1b, p2b, v2b) = run_sim();
	assert_eq!(
		p1a.position.to_array().map(f32::to_bits),
		p1b.position.to_array().map(f32::to_bits)
	);
	assert_eq!(v1a.to_array().map(f32::to_bits), v1b.to_array().map(f32::to_bits));
	assert_eq!(
		p2a.position.to_array().map(f32::to_bits),
		p2b.position.to_array().map(f32::to_bits)
	);
	assert_eq!(v2a.to_array().map(f32::to_bits), v2b.to_array().map(f32::to_bits));
}
