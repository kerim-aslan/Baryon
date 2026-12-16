// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

//! Integration tests for Voronoi/multi-plane body fracture and impact impulse events.

use baryon_collision::{Shape, VoronoiPattern};
use baryon_core::{BodyType, PhysicsError};
use baryon_dynamics::{BodyDesc, FractureOptions, JointDesc, PhysicsWorld, SliceJointPolicy};
use baryon_math::{Plane, Pose, Vec3};

fn add_floor(world: &mut PhysicsWorld) {
	world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, -0.5, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::new(30.0, 0.5, 30.0),
			},
			body_type: BodyType::Static,
			friction: 0.6,
			..Default::default()
		})
		.unwrap();
}

#[test]
fn fracture_body_conserves_mass_momentum_and_settles_stably() {
	let mut world = PhysicsWorld::new();
	world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
	add_floor(&mut world);

	let orig_mass = 24.0_f32;
	let orig_lin = Vec3::new(1.5, 0.5, -1.0);
	let orig_ang = Vec3::new(0.4, -1.2, 0.7);
	let target = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 2.5, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.8),
			},
			mass: orig_mass,
			linear_velocity: orig_lin,
			angular_velocity: orig_ang,
			friction: 0.55,
			..Default::default()
		})
		.unwrap();

	let pattern = VoronoiPattern::Uniform {
		cell_count: 10,
		seed: 2026,
	};
	let res = world
		.fracture_body(target, &pattern, FractureOptions::default())
		.unwrap()
		.expect("box should fracture into multiple pieces");

	assert!(!world.is_body_alive(target));
	assert!(res.pieces.len() >= 6);

	let mut total_mass = 0.0_f32;
	let mut total_momentum = Vec3::ZERO;
	for fp in &res.pieces {
		let v = world.body(fp.body).unwrap();
		total_mass += v.mass_props.mass;
		total_momentum += v.motion.linear_velocity * v.mass_props.mass;
	}
	assert!((total_mass - orig_mass).abs() < 1e-3, "mass mismatch: {total_mass}");
	let expected_momentum = orig_lin * orig_mass;
	assert!(
		(total_momentum - expected_momentum).length() < 1e-2,
		"momentum mismatch: {total_momentum:?} vs {expected_momentum:?}"
	);

	for _ in 0..240 {
		world.step(1.0 / 60.0);
	}
	for fp in &res.pieces {
		let v = world.body(fp.body).unwrap();
		assert!(v.pose.is_finite() && v.motion.linear_velocity.is_finite());
		assert!(v.pose.position.y > -0.1, "shard sank into floor: {}", v.pose.position.y);
		assert!(
			v.motion.linear_velocity.length() < 0.1,
			"shard failed to settle: {:?}",
			v.motion.linear_velocity
		);
	}
}

#[test]
fn slice_body_planes_splits_cube_into_eight_dynamic_octants() {
	let mut world = PhysicsWorld::new();
	world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
	add_floor(&mut world);

	let cube = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 2.0, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(1.0),
			},
			mass: 16.0,
			..Default::default()
		})
		.unwrap();

	let planes = [
		Plane::try_from_point_normal(Vec3::new(0.0, 2.0, 0.0), Vec3::X).unwrap(),
		Plane::try_from_point_normal(Vec3::new(0.0, 2.0, 0.0), Vec3::Y).unwrap(),
		Plane::try_from_point_normal(Vec3::new(0.0, 2.0, 0.0), Vec3::Z).unwrap(),
	];
	let res = world
		.slice_body_planes(
			cube,
			&planes,
			FractureOptions {
				outward_impulse: 8.0,
				..FractureOptions::default()
			},
		)
		.unwrap()
		.expect("3-plane cut must yield 8 octants");

	assert_eq!(res.pieces.len(), 8);
	let total_mass: f32 = res
		.pieces
		.iter()
		.map(|p| world.body(p.body).unwrap().mass_props.mass)
		.sum();
	assert!((total_mass - 16.0).abs() < 1e-3);

	for _ in 0..240 {
		world.step(1.0 / 60.0);
	}
	for fp in &res.pieces {
		let v = world.body(fp.body).unwrap();
		assert!(v.pose.is_finite() && v.pose.position.y > -0.1);
	}
}

#[test]
fn contact_impulse_event_triggers_impact_clustered_fracture() {
	let mut world = PhysicsWorld::new();
	world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
	add_floor(&mut world);

	let wall = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 1.0, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::new(0.4, 1.0, 1.2),
			},
			mass: 10.0,
			friction: 0.6,
			..Default::default()
		})
		.unwrap();

	// Let wall settle onto floor first.
	for _ in 0..30 {
		world.step(1.0 / 60.0);
	}

	let projectile = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(-3.0, 1.2, 0.0)),
			shape: Shape::Sphere { radius: 0.35 },
			mass: 15.0,
			linear_velocity: Vec3::new(25.0, 0.0, 0.0),
			gravity_scale: 0.0,
			use_ccd: true,
			..Default::default()
		})
		.unwrap();

	world.set_contact_impulse_events_enabled(true);
	let mut impact_hit = None;
	for _ in 0..30 {
		world.step(1.0 / 60.0);
		for ev in world.last_contact_impulse_events() {
			let hits_pair =
				(ev.body_a == wall && ev.body_b == projectile) || (ev.body_a == projectile && ev.body_b == wall);
			if hits_pair && ev.total_normal_impulse > 50.0 {
				impact_hit = Some(*ev);
				break;
			}
		}
		if impact_hit.is_some() {
			break;
		}
	}

	let hit = impact_hit.expect("projectile must produce high normal impulse against wall");
	assert!(hit.max_point_impulse > 20.0);
	assert!(hit.impact_point.is_finite());

	let res = world
		.fracture_body(
			wall,
			&VoronoiPattern::ImpactClustered {
				impact_point: hit.impact_point,
				cell_count: 12,
				concentration: 2.5,
				seed: 77,
			},
			FractureOptions {
				outward_impulse: 12.0,
				..FractureOptions::default()
			},
		)
		.unwrap()
		.expect("wall must shatter on impact");

	assert!(res.pieces.len() >= 8);
	for _ in 0..180 {
		world.step(1.0 / 60.0);
	}
	for fp in &res.pieces {
		let v = world.body(fp.body).unwrap();
		assert!(v.pose.is_finite() && v.motion.linear_velocity.length() < 100.0);
	}
}

#[test]
fn fracture_body_joint_reattach_break_capacity_and_sleep_wake() {
	let mut world = PhysicsWorld::new();
	world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
	add_floor(&mut world);

	let anchor = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 4.0, 0.0)),
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();
	let plank = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 2.0, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::new(1.0, 0.3, 0.3),
			},
			..Default::default()
		})
		.unwrap();

	let mut jdesc = JointDesc::ball_socket(anchor, plank);
	jdesc.local_anchor_b = Vec3::new(0.8, 0.0, 0.0);
	let jh = world.create_joint(jdesc).unwrap();

	// CapacityExceeded leaves world untouched.
	world.set_max_body_capacity(Some(3));
	let pattern = VoronoiPattern::Custom(vec![Vec3::new(-0.5, 2.0, 0.0), Vec3::new(0.5, 2.0, 0.0)]);
	assert_eq!(
		world.fracture_body(plank, &pattern, FractureOptions::default()),
		Err(PhysicsError::CapacityExceeded)
	);
	assert!(world.is_body_alive(plank));

	// Lift capacity and fracture with ReattachOrBreak.
	world.set_max_body_capacity(None);
	let res = world
		.fracture_body(plank, &pattern, FractureOptions::default())
		.unwrap()
		.unwrap();
	assert_eq!(res.pieces.len(), 2);

	let j = world.joint(jh).expect("joint must reattach to nearest shard");
	let attached = j.common.body_b;
	assert!(res.pieces.iter().any(|p| p.body == attached));

	// Fracture attached shard with BreakAll => joint is destroyed.
	let _ = world
		.fracture_body(
			attached,
			&VoronoiPattern::Uniform {
				cell_count: 3,
				seed: 11,
			},
			FractureOptions {
				joint_policy: SliceJointPolicy::BreakAll,
				..FractureOptions::default()
			},
		)
		.unwrap()
		.unwrap();
	assert!(world.joint(jh).is_err());

	// Sleeping stack wake-up on fracture_body.
	let base = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(6.0, 0.5, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.5),
			},
			..Default::default()
		})
		.unwrap();
	let top = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(6.0, 1.5, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.5),
			},
			..Default::default()
		})
		.unwrap();
	for _ in 0..180 {
		world.step(1.0 / 60.0);
	}
	assert!(world.body(top).unwrap().is_sleeping());
	let _ = world
		.fracture_body(
			base,
			&VoronoiPattern::Uniform { cell_count: 4, seed: 9 },
			FractureOptions {
				outward_impulse: 2.0,
				..FractureOptions::default()
			},
		)
		.unwrap()
		.unwrap();
	assert!(!world.body(top).unwrap().is_sleeping());
}

#[test]
fn fracture_and_impulse_events_are_deterministic_t1_vs_t4() {
	let run = |threads: usize| -> (Vec<[u32; 3]>, u32) {
		let mut world = PhysicsWorld::new();
		world.set_contact_impulse_events_enabled(true);
		let mut s = *world.settings();
		s.thread_count = threads;
		world.set_settings(s);
		world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
		add_floor(&mut world);

		let block = world
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(0.0, 2.0, 0.0)),
				shape: Shape::Box {
					half_extents: Vec3::splat(0.75),
				},
				mass: 12.0,
				angular_velocity: Vec3::new(0.5, 1.0, -0.4),
				..Default::default()
			})
			.unwrap();

		let res = world
			.fracture_body(
				block,
				&VoronoiPattern::Uniform {
					cell_count: 8,
					seed: 555,
				},
				FractureOptions {
					outward_impulse: 4.0,
					..FractureOptions::default()
				},
			)
			.unwrap()
			.unwrap();

		let mut max_imp = 0.0_f32;
		for _ in 0..90 {
			world.step(1.0 / 60.0);
			for ev in world.last_contact_impulse_events() {
				max_imp = max_imp.max(ev.total_normal_impulse);
			}
		}

		let positions = res
			.pieces
			.iter()
			.map(|fp| world.body(fp.body).unwrap().pose.position.to_array().map(f32::to_bits))
			.collect();
		(positions, max_imp.to_bits())
	};

	assert_eq!(run(1), run(4));
}

fn run_bullet_vs_glass(bullet_speed: f32, fracture_threshold: f32) -> Option<usize> {
	let mut world = PhysicsWorld::new();
	world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
	add_floor(&mut world);

	// Thin upright glass pane (6 cm thick, 2.4 m tall, 3.0 m wide) resting on the floor.
	let glass = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 1.2, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::new(0.03, 1.2, 1.5),
			},
			mass: 15.0,
			friction: 0.4,
			restitution: 0.1,
			..Default::default()
		})
		.unwrap();

	// Settle glass on floor.
	for _ in 0..20 {
		world.step(1.0 / 60.0);
	}

	// High-speed CCD bullet aimed slightly off-center at (0, 1.5, 0.35).
	let bullet = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(-4.0, 1.5, 0.35)),
			shape: Shape::Sphere { radius: 0.07 },
			mass: 0.4,
			linear_velocity: Vec3::new(bullet_speed, 0.0, 0.0),
			gravity_scale: 0.0,
			use_ccd: true,
			..Default::default()
		})
		.unwrap();

	world.set_contact_impulse_events_enabled(true);
	let mut hit_event = None;
	for _ in 0..120 {
		world.step(1.0 / 60.0);
		for ev in world.last_contact_impulse_events() {
			let is_bullet_glass =
				(ev.body_a == glass && ev.body_b == bullet) || (ev.body_a == bullet && ev.body_b == glass);
			if is_bullet_glass && ev.total_normal_impulse >= fracture_threshold {
				hit_event = Some(*ev);
				break;
			}
		}
		if hit_event.is_some() {
			break;
		}
	}

	let hit = hit_event?;
	assert!((hit.impact_point.y - 1.5).abs() < 0.25);
	assert!((hit.impact_point.z - 0.35).abs() < 0.25);

	let excess = (hit.total_normal_impulse - fracture_threshold).max(0.0);
	let cell_count = (12 + (excess * 0.35) as usize).clamp(12, 28);
	let res = world
		.fracture_body(
			glass,
			&VoronoiPattern::ImpactClustered {
				impact_point: hit.impact_point,
				cell_count,
				concentration: 4.0,
				seed: 404,
			},
			FractureOptions {
				min_mass: 1e-3,
				outward_impulse: 0.0,
				..FractureOptions::default()
			},
		)
		.unwrap()
		.expect("glass pane must shatter into shards");

	let shard_count = res.pieces.len();
	for _ in 0..180 {
		world.step(1.0 / 60.0);
	}
	for fp in &res.pieces {
		let v = world.body(fp.body).unwrap();
		assert!(v.pose.is_finite() && v.motion.linear_velocity.is_finite());
		assert!(
			v.pose.position.y > -0.1,
			"glass shard sank below floor: {}",
			v.pose.position.y
		);
	}
	Some(shard_count)
}

#[test]
fn bullet_shatters_thin_glass_pane_around_impact_point() {
	let fracture_threshold = 10.0_f32;
	let slow_bullet_speed = 5.0_f32;
	let fast_bullet_speed = 120.0_f32;

	assert!(
		run_bullet_vs_glass(slow_bullet_speed, fracture_threshold).is_none(),
		"slow bullet below impulse threshold should not shatter glass"
	);

	let shard_count = run_bullet_vs_glass(fast_bullet_speed, fracture_threshold)
		.expect("CCD bullet must hit and shatter thin glass pane");
	assert!(shard_count >= 14, "expected >= 14 glass shards, got {shard_count}");
}
