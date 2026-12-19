// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

//! Integration tests for rigid-body plane slicing (`PhysicsWorld::slice_body`).

use baryon_collision::Shape;
use baryon_core::{BodyType, PhysicsError};
use baryon_dynamics::{BodyDesc, JointDesc, PhysicsWorld, SliceJointPolicy, SliceOptions};
use baryon_math::{Plane, Pose, Vec3};

#[test]
fn slice_body_conserves_mass_momentum_and_settles_on_floor() {
	let mut world = PhysicsWorld::new();
	world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
	world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, -0.5, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::new(20.0, 0.5, 20.0),
			},
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();

	let orig_mass = 12.0_f32;
	let orig_lin = Vec3::new(2.0, 1.0, -1.5);
	let orig_ang = Vec3::new(0.5, 3.0, -0.8);
	let box_h = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 2.0, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::new(0.5, 0.5, 0.5),
			},
			mass: orig_mass,
			linear_velocity: orig_lin,
			angular_velocity: orig_ang,
			..Default::default()
		})
		.unwrap();

	let plane = Plane::try_from_point_normal(Vec3::new(0.1, 2.0, 0.0), Vec3::new(1.0, 0.4, 0.0)).unwrap();
	let res = world
		.slice_body(box_h, plane, SliceOptions::default())
		.unwrap()
		.expect("box must be sliced");

	assert!(!world.is_body_alive(box_h));
	let vp = world.body(res.positive_body).unwrap();
	let vn = world.body(res.negative_body).unwrap();

	// Mass conservation.
	let m_sum = vp.mass_props.mass + vn.mass_props.mass;
	assert!((m_sum - orig_mass).abs() < 1e-4, "mass sum={m_sum}");

	// Linear momentum conservation: m+ * v+ + m- * v- == m_orig * v_orig.
	let p_after = vp.motion.linear_velocity * vp.mass_props.mass + vn.motion.linear_velocity * vn.mass_props.mass;
	let p_before = orig_lin * orig_mass;
	assert!(
		(p_after - p_before).length() < 1e-2,
		"momentum mismatch: {p_after:?} vs {p_before:?}"
	);

	// Simulate until pieces land and settle cleanly.
	for _ in 0..180 {
		world.step(1.0 / 60.0);
	}
	let vp_end = world.body(res.positive_body).unwrap();
	let vn_end = world.body(res.negative_body).unwrap();
	assert!(vp_end.pose.position.is_finite() && vp_end.pose.position.y > 0.0);
	assert!(vn_end.pose.position.is_finite() && vn_end.pose.position.y > 0.0);
}

#[test]
fn slice_body_recursive_multi_generation_cuts() {
	let mut world = PhysicsWorld::new();
	world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
	world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, -0.5, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::new(20.0, 0.5, 20.0),
			},
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();

	let root = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 3.0, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(1.0),
			},
			mass: 16.0,
			..Default::default()
		})
		.unwrap();

	// Cut 1: oblique plane -> 2 ConvexHull halves.
	let p1 = Plane::try_from_point_normal(Vec3::new(0.0, 3.0, 0.0), Vec3::new(1.0, 0.5, 0.0)).unwrap();
	let opts = SliceOptions {
		separation_impulse: 0.5,
		..SliceOptions::default()
	};
	let r1 = world.slice_body(root, p1, opts).unwrap().unwrap();

	// Cut 2: slice both halves along Z = 0 -> 4 ConvexHull quarters.
	let p2 = Plane::try_from_point_normal(Vec3::new(0.0, 3.0, 0.0), Vec3::Z).unwrap();
	let r2a = world.slice_body(r1.positive_body, p2, opts).unwrap().unwrap();
	let r2b = world.slice_body(r1.negative_body, p2, opts).unwrap().unwrap();

	let pieces = [
		r2a.positive_body,
		r2a.negative_body,
		r2b.positive_body,
		r2b.negative_body,
	];
	let total_mass: f32 = pieces.iter().map(|&h| world.body(h).unwrap().mass_props.mass).sum();
	assert!((total_mass - 16.0).abs() < 1e-2, "4-piece total mass={total_mass}");

	for _ in 0..180 {
		world.step(1.0 / 60.0);
	}
	for &h in &pieces {
		let v = world.body(h).unwrap();
		assert!(v.pose.position.is_finite() && v.pose.position.y > 0.0);
	}
}

#[test]
fn slice_body_wakes_sleeping_stack_above() {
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
	let base = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 0.5, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.5),
			},
			..Default::default()
		})
		.unwrap();
	let top = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 1.5, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.5),
			},
			..Default::default()
		})
		.unwrap();

	for _ in 0..180 {
		world.step(1.0 / 60.0);
	}
	assert!(
		world.body(top).unwrap().state.is_sleeping(),
		"top box should sleep before slice"
	);

	let plane = Plane::try_from_point_normal(Vec3::new(0.0, 0.5, 0.0), Vec3::X).unwrap();
	let _ = world
		.slice_body(
			base,
			plane,
			SliceOptions {
				separation_impulse: 3.0,
				..SliceOptions::default()
			},
		)
		.unwrap()
		.unwrap();

	assert!(
		!world.body(top).unwrap().state.is_sleeping(),
		"slicing supporter must wake top box"
	);
}

#[test]
fn slice_body_joint_reattach_break_and_capacity() {
	let mut world = PhysicsWorld::new();
	world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));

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
				half_extents: Vec3::new(1.0, 0.2, 0.2),
			},
			..Default::default()
		})
		.unwrap();

	// Attach ball-socket joint at local x = +0.8 on the plank.
	let mut jdesc = JointDesc::ball_socket(anchor, plank);
	jdesc.local_anchor_b = Vec3::new(0.8, 0.0, 0.0);
	let jh = world.create_joint(jdesc).unwrap();

	// Capacity check: 2 bodies live, cap = 2 => slicing must return CapacityExceeded without mutating.
	world.set_max_body_capacity(Some(2));
	let plane = Plane::try_from_point_normal(Vec3::new(0.0, 2.0, 0.0), Vec3::X).unwrap();
	assert_eq!(
		world.slice_body(plank, plane, SliceOptions::default()),
		Err(PhysicsError::CapacityExceeded)
	);
	assert!(world.is_body_alive(plank));

	// Lift capacity and slice with ReattachOrBreak => joint must stay alive on positive_body!
	world.set_max_body_capacity(None);
	let res = world
		.slice_body(plank, plane, SliceOptions::default())
		.unwrap()
		.unwrap();
	let j = world.joint(jh).expect("joint must be preserved and reattached");
	assert_eq!(j.common.body_b, res.positive_body);
	assert!(
		(j.common.local_anchor_b.x - 0.3).abs() < 1e-4,
		"anchor shifted to new CoM"
	);

	// Now slice positive_body with BreakAll => joint must be destroyed.
	let plane2 = Plane::try_from_point_normal(Vec3::new(0.5, 2.0, 0.0), Vec3::X).unwrap();
	let _ = world
		.slice_body(
			res.positive_body,
			plane2,
			SliceOptions {
				joint_policy: SliceJointPolicy::BreakAll,
				..SliceOptions::default()
			},
		)
		.unwrap()
		.unwrap();
	assert!(world.joint(jh).is_err(), "BreakAll must destroy attached joints");
}

#[test]
fn slice_body_is_bit_identical_t1_vs_t4() {
	let run = |threads: usize| -> ([u32; 3], [u32; 3]) {
		let mut world = PhysicsWorld::new();
		let mut s = *world.settings();
		s.thread_count = threads;
		world.set_settings(s);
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
		let h = world
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(0.0, 2.0, 0.0)),
				shape: Shape::Box {
					half_extents: Vec3::splat(0.6),
				},
				angular_velocity: Vec3::new(1.0, 2.0, 0.5),
				..Default::default()
			})
			.unwrap();
		let plane = Plane::try_from_point_normal(Vec3::new(0.05, 2.0, 0.0), Vec3::new(1.0, 0.7, -0.3)).unwrap();
		let r = world
			.slice_body(
				h,
				plane,
				SliceOptions {
					separation_impulse: 1.0,
					..SliceOptions::default()
				},
			)
			.unwrap()
			.unwrap();
		for _ in 0..60 {
			world.step(1.0 / 60.0);
		}
		(
			world
				.body(r.positive_body)
				.unwrap()
				.pose
				.position
				.to_array()
				.map(f32::to_bits),
			world
				.body(r.negative_body)
				.unwrap()
				.pose
				.position
				.to_array()
				.map(f32::to_bits),
		)
	};

	assert_eq!(run(1), run(4));
}

#[test]
fn sliced_convex_hulls_rest_without_sinking_or_jitter() {
	let mut world = PhysicsWorld::new();
	world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
	world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, -0.5, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::new(20.0, 0.5, 20.0),
			},
			body_type: BodyType::Static,
			friction: 0.6,
			..Default::default()
		})
		.unwrap();

	let cube = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 1.1, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(1.0),
			},
			mass: 8.0,
			friction: 0.55,
			..Default::default()
		})
		.unwrap();
	let plane = Plane::try_from_point_normal(Vec3::new(0.0, 1.1, 0.0), Vec3::new(1.0, 0.55, 0.0)).unwrap();
	let res = world
		.slice_body(
			cube,
			plane,
			SliceOptions {
				separation_impulse: 1.0,
				..SliceOptions::default()
			},
		)
		.unwrap()
		.unwrap();

	for _ in 0..240 {
		world.step(1.0 / 60.0);
	}

	for bh in [res.positive_body, res.negative_body] {
		let v = world.body(bh).unwrap();
		let min_y = match &v.collider.shape {
			Shape::ConvexHull(hull) => hull
				.vertices()
				.iter()
				.map(|&p| v.pose.transform_point(p).y)
				.fold(f32::INFINITY, f32::min),
			_ => v.world_aabb().min.y,
		};
		assert!(min_y > -0.025, "sliced hull sank into floor: min_y={min_y}");
		assert!(
			v.motion.linear_velocity.length() < 0.05 && v.motion.angular_velocity.length() < 0.05,
			"sliced hull is still jittering: lin={:?} ang={:?}",
			v.motion.linear_velocity,
			v.motion.angular_velocity
		);
	}
}

#[test]
fn slicing_showcase_five_consecutive_slices_stay_stable_and_finite() {
	let mut world = PhysicsWorld::new();
	world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
	world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, -0.5, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::new(18.0, 0.5, 18.0),
			},
			body_type: BodyType::Static,
			friction: 0.6,
			..Default::default()
		})
		.unwrap();
	world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 1.1, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(1.0),
			},
			mass: 8.0,
			friction: 0.55,
			..Default::default()
		})
		.unwrap();
	for i in 0..3 {
		world
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(-2.8, (i as f32).mul_add(1.02, 0.55), 0.0)),
				shape: Shape::Box {
					half_extents: Vec3::splat(0.5),
				},
				mass: 2.0,
				friction: 0.55,
				..Default::default()
			})
			.unwrap();
	}
	world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(2.8, 1.0, -0.6)),
			shape: Shape::Cylinder {
				radius: 0.65,
				half_height: 0.95,
			},
			mass: 4.0,
			friction: 0.5,
			..Default::default()
		})
		.unwrap();
	world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(2.8, 0.85, 1.4)),
			shape: Shape::Sphere { radius: 0.75 },
			mass: 3.0,
			friction: 0.45,
			..Default::default()
		})
		.unwrap();

	let normals = [
		Vec3::new(1.0, 0.55, 0.0),
		Vec3::new(-0.4, 1.0, 0.45),
		Vec3::new(0.0, 0.25, 1.0),
		Vec3::new(0.85, -0.35, 0.4),
		Vec3::X,
	];
	let opts = SliceOptions {
		separation_impulse: 1.0,
		..SliceOptions::default()
	};

	for (round, &cut_normal) in normals.iter().enumerate() {
		for _ in 0..10 {
			world.step(1.0 / 60.0);
		}
		let targets: Vec<_> = world
			.iter_bodies()
			.filter(|v| v.body_type() == BodyType::Dynamic && !v.collider.is_trigger)
			.map(|v| (v.handle, v.pose.position))
			.collect();
		for (h, pos) in targets {
			let plane = Plane::try_from_point_normal(pos, cut_normal).unwrap();
			let _ = world.slice_body(h, plane, opts).unwrap();
		}
		for step in 0..15 {
			world.step(1.0 / 60.0);
			for v in world.iter_bodies() {
				assert!(
					v.pose.is_finite() && v.motion.linear_velocity.is_finite() && v.motion.angular_velocity.is_finite(),
					"NaN/Inf after round {} step {}",
					round + 1,
					step
				);
				assert!(
					v.motion.linear_velocity.length() < 150.0,
					"Velocity explosion ({}) after round {} step {} on {:?} (mass={})",
					v.motion.linear_velocity.length(),
					round + 1,
					step,
					v.handle,
					v.mass_props.mass
				);
			}
		}
		if round == 0 || round == 1 {
			for _ in 0..360 {
				world.step(1.0 / 60.0);
			}
			let mut max_pen = 0.0_f32;
			let mut worst_min_y = 0.0_f32;
			let mut awake_cnt = 0usize;
			for m in world.manifolds() {
				max_pen = max_pen.max(m.penetration);
			}
			for v in world.iter_bodies() {
				if v.body_type() != BodyType::Dynamic {
					continue;
				}
				if !v.is_sleeping() {
					awake_cnt += 1;
				}
				let min_y = match &v.collider.shape {
					Shape::ConvexHull(hull) => hull
						.vertices()
						.iter()
						.map(|&p| v.pose.transform_point(p).y)
						.fold(f32::INFINITY, f32::min),
					_ => v.world_aabb().min.y,
				};
				worst_min_y = worst_min_y.min(min_y);
			}
			assert!(
				max_pen < 0.02 && worst_min_y > -0.025 && awake_cnt == 0,
				"Round {} failed to settle cleanly: awake={} max_pen={:.4} worst_min_y={:.4}",
				round + 1,
				awake_cnt,
				max_pen,
				worst_min_y
			);
		}
	}
}

#[test]
fn slice_body_wakes_joint_connected_sleeping_partner() {
	let mut world = PhysicsWorld::new();
	world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
	let mut settings = *world.settings();
	settings.set_sleeping(true);
	settings.time_to_sleep = 0.2;
	world.set_settings(settings);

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

	let target = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(-2.0, 0.5, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.5),
			},
			..Default::default()
		})
		.unwrap();
	let partner = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(2.0, 0.5, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.5),
			},
			..Default::default()
		})
		.unwrap();
	let jh = world.create_joint(JointDesc::distance(target, partner, 4.0)).unwrap();

	for _ in 0..90 {
		world.step(1.0 / 60.0);
	}
	assert!(world.body(target).unwrap().is_sleeping());
	assert!(world.body(partner).unwrap().is_sleeping());

	let cut = Plane::try_from_point_normal(Vec3::new(-2.0, 0.5, 0.0), Vec3::X).unwrap();
	let res = world.slice_body(target, cut, SliceOptions::default()).unwrap().unwrap();
	assert!(!world.body(partner).unwrap().is_sleeping());
	assert!(world.joint(jh).is_ok());
	assert!(
		world.joint(jh).unwrap().common.body_a == res.positive_body
			|| world.joint(jh).unwrap().common.body_a == res.negative_body
	);
}
