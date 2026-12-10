// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

//! Full PEEL `TestScenes_Joints.cpp` test suite.

use baryon::math::{Pose, Vec3};
use baryon::{BodyDesc, BodyType, JointDesc, PhysicsWorld, Shape, SimulationSettings};

fn world_default() -> PhysicsWorld {
	let mut w = PhysicsWorld::new();
	w.set_settings(SimulationSettings {
		thread_count: 4,
		..Default::default()
	});
	w.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
	w
}

fn add_ground(w: &mut PhysicsWorld, half_w: f32) {
	w.create_body(BodyDesc {
		pose: Pose::from_position(Vec3::new(0.0, -0.5, 0.0)),
		shape: Shape::Box {
			half_extents: Vec3::new(half_w, 0.5, half_w),
		},
		body_type: BodyType::Static,
		friction: 0.6,
		..Default::default()
	})
	.unwrap();
}

#[test]
fn peel_joints_spherical_hinge_fixed_distance_spring() {
	let mut w = world_default();
	let anchor = w
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 8.0, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.3),
			},
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();

	// 1. SphericalJoint
	let sph_bob = w
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(2.0, 8.0, 0.0)),
			shape: Shape::Sphere { radius: 0.4 },
			mass: 2.0,
			..Default::default()
		})
		.unwrap();
	w.create_joint(JointDesc::ball_socket(anchor, sph_bob).with_anchors(Vec3::ZERO, Vec3::new(-2.0, 0.0, 0.0)))
		.unwrap();

	// 2. HingeJoint with motor
	let hinge_arm = w
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 8.0, 3.0)),
			shape: Shape::Box {
				half_extents: Vec3::new(1.0, 0.15, 0.15),
			},
			mass: 2.0,
			..Default::default()
		})
		.unwrap();
	w.create_joint(
		JointDesc::revolute(anchor, hinge_arm, Vec3::Z, Vec3::Z)
			.with_anchors(Vec3::new(0.0, 0.0, 3.0), Vec3::new(-1.0, 0.0, 0.0))
			.with_motor(4.0, 50.0),
	)
	.unwrap();

	// 3. FixedJoint
	let fixed_b = w
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(-2.0, 8.0, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.4),
			},
			mass: 5.0,
			..Default::default()
		})
		.unwrap();
	w.create_joint(JointDesc::fixed(anchor, fixed_b).with_anchors(Vec3::new(-1.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0)))
		.unwrap();

	// 4. DistanceJoint & 5. SpringJoint
	let dist_b = w
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 5.0, -3.0)),
			shape: Shape::Sphere { radius: 0.4 },
			mass: 2.0,
			..Default::default()
		})
		.unwrap();
	w.create_joint(JointDesc::distance(anchor, dist_b, 3.0).with_anchors(Vec3::new(0.0, 0.0, -3.0), Vec3::ZERO))
		.unwrap();

	let spr_b = w
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 4.0, -6.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.4),
			},
			mass: 2.0,
			..Default::default()
		})
		.unwrap();
	w.create_joint(
		JointDesc::spring(anchor, spr_b, 2.5, 60.0, 4.0).with_anchors(Vec3::new(0.0, 0.0, -6.0), Vec3::ZERO),
	)
	.unwrap();

	for _ in 0..120 {
		w.step(1.0 / 60.0);
	}
	for v in w.iter_bodies() {
		assert!(v.pose.is_finite());
	}
	// Fixed body should stay near y=8
	assert!((w.body(fixed_b).unwrap().pose.position.y - 8.0).abs() < 0.2);
}

#[test]
fn peel_joints_spherical_and_hinge_chains_16() {
	let mut w = world_default();
	let a1 = w
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(-4.0, 12.0, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.2),
			},
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();
	let a2 = w
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(4.0, 12.0, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.2),
			},
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();

	let mut prev1 = a1;
	let mut prev2 = a2;
	for i in 0..16 {
		let l1 = w
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(-4.0 + (i as f32 + 0.5) * 0.6, 12.0, 0.0)),
				shape: Shape::Box {
					half_extents: Vec3::new(0.25, 0.1, 0.1),
				},
				mass: if i == 15 { 15.0 } else { 1.0 },
				..Default::default()
			})
			.unwrap();
		w.create_joint(
			JointDesc::ball_socket(prev1, l1)
				.with_anchors(
					if i == 0 { Vec3::ZERO } else { Vec3::new(0.3, 0.0, 0.0) },
					Vec3::new(-0.3, 0.0, 0.0),
				)
				.with_collide_connected(false),
		)
		.unwrap();
		prev1 = l1;

		let l2 = w
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(4.0 + (i as f32 + 0.5) * 0.6, 12.0, 0.0)),
				shape: Shape::Box {
					half_extents: Vec3::new(0.25, 0.1, 0.1),
				},
				mass: 1.0,
				..Default::default()
			})
			.unwrap();
		w.create_joint(
			JointDesc::revolute(prev2, l2, Vec3::Z, Vec3::Z)
				.with_anchors(
					if i == 0 { Vec3::ZERO } else { Vec3::new(0.3, 0.0, 0.0) },
					Vec3::new(-0.3, 0.0, 0.0),
				)
				.with_collide_connected(false),
		)
		.unwrap();
		prev2 = l2;
	}
	for _ in 0..120 {
		w.step(1.0 / 60.0);
	}
	for v in w.iter_bodies() {
		assert!(v.pose.is_finite());
	}
}

#[test]
fn peel_joints_spherical_net_5x5() {
	let mut w = world_default();
	let n = 5usize;
	let mut grid = vec![vec![]; n];
	for (iz, row) in grid.iter_mut().enumerate() {
		for ix in 0..n {
			let is_corner = (ix == 0 || ix == n - 1) && (iz == 0 || iz == n - 1);
			let h = w
				.create_body(BodyDesc {
					pose: Pose::from_position(Vec3::new(ix as f32 * 0.65, 8.0, iz as f32 * 0.65)),
					shape: Shape::Sphere { radius: 0.25 },
					body_type: if is_corner { BodyType::Static } else { BodyType::Dynamic },
					mass: 1.0,
					..Default::default()
				})
				.unwrap();
			row.push(h);
		}
	}
	for iz in 0..n {
		for ix in 0..n {
			if ix + 1 < n {
				w.create_joint(JointDesc::distance(grid[iz][ix], grid[iz][ix + 1], 0.65))
					.unwrap();
			}
			if iz + 1 < n {
				w.create_joint(JointDesc::distance(grid[iz][ix], grid[iz + 1][ix], 0.65))
					.unwrap();
			}
		}
	}
	// Drop a heavy sphere onto the center of the net
	let ball = w
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(1.3, 10.5, 1.3)),
			shape: Shape::Sphere { radius: 0.85 },
			mass: 8.0,
			..Default::default()
		})
		.unwrap();
	for _ in 0..150 {
		w.step(1.0 / 60.0);
	}
	assert!(w.body(ball).unwrap().pose.is_finite());
	assert!(
		w.body(ball).unwrap().pose.position.y > 4.0,
		"spherical net should catch heavy ball"
	);
}

#[test]
fn peel_joints_bridge_using_hinges_and_catenary() {
	let mut w = world_default();
	add_ground(&mut w, 30.0);
	let left = w
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(-7.0, 5.0, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.5),
			},
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();
	let right = w
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(7.0, 5.0, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.5),
			},
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();
	let mut prev = left;
	for i in 0..12 {
		let p = w
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(-6.0 + i as f32 * 1.1, 5.0, 0.0)),
				shape: Shape::Box {
					half_extents: Vec3::new(0.5, 0.12, 1.5),
				},
				mass: 3.0,
				..Default::default()
			})
			.unwrap();
		w.create_joint(
			JointDesc::revolute(prev, p, Vec3::Z, Vec3::Z)
				.with_anchors(Vec3::new(0.55, 0.0, 0.0), Vec3::new(-0.55, 0.0, 0.0))
				.with_collide_connected(false),
		)
		.unwrap();
		prev = p;
	}
	w.create_joint(
		JointDesc::revolute(prev, right, Vec3::Z, Vec3::Z)
			.with_anchors(Vec3::new(0.55, 0.0, 0.0), Vec3::new(-0.55, 0.0, 0.0))
			.with_collide_connected(false),
	)
	.unwrap();
	for _ in 0..150 {
		w.step(1.0 / 60.0);
	}
	for v in w.iter_bodies() {
		assert!(v.pose.is_finite());
		if v.body_type() == BodyType::Dynamic {
			assert!(v.pose.position.y > 1.0, "bridge plank fell: y={}", v.pose.position.y);
		}
	}
}

#[test]
fn peel_joints_pile_of_16_ragdolls() {
	let mut w = world_default();
	add_ground(&mut w, 25.0);
	for r in 0..16 {
		let base = Vec3::new(
			((r % 4) as f32 - 1.5) * 1.8,
			2.0 + (r / 4) as f32 * 2.2,
			((r / 4) as f32 - 1.5) * 0.6,
		);
		let p = w
			.create_body(BodyDesc {
				pose: Pose::from_position(base),
				shape: Shape::Box {
					half_extents: Vec3::new(0.2, 0.14, 0.14),
				},
				mass: 8.0,
				..Default::default()
			})
			.unwrap();
		let t = w
			.create_body(BodyDesc {
				pose: Pose::from_position(base + Vec3::new(0.0, 0.42, 0.0)),
				shape: Shape::Box {
					half_extents: Vec3::new(0.22, 0.26, 0.14),
				},
				mass: 12.0,
				..Default::default()
			})
			.unwrap();
		let h = w
			.create_body(BodyDesc {
				pose: Pose::from_position(base + Vec3::new(0.0, 0.85, 0.0)),
				shape: Shape::Sphere { radius: 0.16 },
				mass: 3.5,
				..Default::default()
			})
			.unwrap();
		w.create_joint(
			JointDesc::cone_twist(p, t, Vec3::Y, Vec3::Y)
				.with_anchors(Vec3::new(0.0, 0.15, 0.0), Vec3::new(0.0, -0.27, 0.0))
				.with_swing_limit(0.6)
				.with_collide_connected(false),
		)
		.unwrap();
		w.create_joint(
			JointDesc::cone_twist(t, h, Vec3::Y, Vec3::Y)
				.with_anchors(Vec3::new(0.0, 0.27, 0.0), Vec3::new(0.0, -0.17, 0.0))
				.with_swing_limit(0.7)
				.with_collide_connected(false),
		)
		.unwrap();
	}
	for _ in 0..120 {
		w.step(1.0 / 60.0);
	}
	for v in w.iter_bodies() {
		assert!(v.pose.is_finite() && v.pose.position.y > -1.0);
	}
}
