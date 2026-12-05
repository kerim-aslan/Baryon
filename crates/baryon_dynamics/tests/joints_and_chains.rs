// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

//! Integration tests for joint constraints, motors, limits, and breakable chains.

use baryon_collision::Shape;
use baryon_core::BodyType;
use baryon_dynamics::{BodyDesc, JointDesc, JointKind, PhysicsWorld};
use baryon_math::{Pose, Quat, Vec3};
use core::f32::consts::PI;

#[test]
fn distance_pendulum_period_and_length_conservation() {
	let mut world = PhysicsWorld::new();
	let g = 9.81_f32;
	world.set_acceleration_field(Vec3::new(0.0, -g, 0.0));
	let mut s = *world.settings();
	s.set_sleeping(false);
	world.set_settings(s);

	let l = 2.0_f32;
	let pivot = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 5.0, 0.0)),
			shape: Shape::Sphere { radius: 0.1 },
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();

	let theta0 = 10.0_f32.to_radians();
	let bob_pos = Vec3::new(l * theta0.sin(), l.mul_add(-theta0.cos(), 5.0), 0.0);
	let bob = world
		.create_body(BodyDesc {
			pose: Pose::from_position(bob_pos),
			shape: Shape::Sphere { radius: 0.1 },
			mass: 2.0,
			linear_damping: 0.0,
			angular_damping: 0.0,
			..Default::default()
		})
		.unwrap();

	let _jh = world
		.create_joint(JointDesc::distance(pivot, bob, l).with_collide_connected(false))
		.unwrap();

	let mut max_len_err = 0.0_f32;
	let mut prev_x = bob_pos.x;
	let mut crossings = Vec::new();
	let dt = 1.0 / 120.0;
	for step in 1..=720 {
		world.step(dt);
		let p = world.body(bob).unwrap().pose.position;
		let dist = (p - Vec3::new(0.0, 5.0, 0.0)).length();
		max_len_err = max_len_err.max((dist - l).abs());
		if prev_x > 0.0 && p.x <= 0.0 {
			let frac = prev_x / (prev_x - p.x);
			crossings.push(((step - 1) as f32 + frac) * dt);
		}
		prev_x = p.x;
	}

	assert!(
		max_len_err < 5e-4,
		"distance pendulum length drift {max_len_err} exceeded 0.5 mm"
	);
	assert!(crossings.len() >= 2, "pendulum must complete >= 1 full period");
	let measured_t = crossings[1] - crossings[0];
	let theoretical_t = 2.0 * PI * (l / g).sqrt();
	let rel_err = (measured_t - theoretical_t).abs() / theoretical_t;
	assert!(
		rel_err < 0.02,
		"pendulum period {measured_t:.4}s vs theoretical {theoretical_t:.4}s (err={rel_err:.4})"
	);
}

#[test]
fn heavy_ball_socket_chain_50_to_1_has_submillimeter_separation() {
	let mut world = PhysicsWorld::new();
	world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
	let mut s = *world.settings();
	s.set_sleeping(false);
	world.set_settings(s);

	let anchor = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 12.0, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.25),
			},
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();

	let mut joints = Vec::new();
	let mut prev = anchor;
	for i in 1..=6 {
		let is_last = i == 6;
		let shape = if is_last {
			Shape::Sphere { radius: 0.65 }
		} else {
			Shape::Box {
				half_extents: Vec3::new(0.45, 0.15, 0.15),
			}
		};
		let x_pos = if is_last { i as f32 + 0.15 } else { i as f32 };
		let link = world
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(x_pos, 12.0, 0.0)),
				shape,
				mass: if is_last { 50.0 } else { 1.0 },
				..Default::default()
			})
			.unwrap();
		let pivot = Vec3::new(i as f32 - 0.5, 12.0, 0.0);
		let pa = *world.body(prev).unwrap().pose;
		let pb = *world.body(link).unwrap().pose;
		let jh = world
			.create_joint(
				JointDesc::ball_socket(prev, link)
					.with_anchors(pa.inverse_transform_point(pivot), pb.inverse_transform_point(pivot))
					.with_collide_connected(false),
			)
			.unwrap();
		joints.push(jh);
		prev = link;
	}

	let mut max_sep = 0.0_f32;
	for _ in 0..300 {
		world.step(1.0 / 60.0);
		for &jh in &joints {
			let j = world.joint(jh).unwrap();
			let pa = world.body(j.common.body_a).unwrap().pose;
			let pb = world.body(j.common.body_b).unwrap().pose;
			let wa = pa.transform_point(j.common.local_anchor_a);
			let wb = pb.transform_point(j.common.local_anchor_b);
			max_sep = max_sep.max((wa - wb).length());
		}
	}

	assert!(
		max_sep < 0.001,
		"50:1 BallSocket chain max anchor separation {max_sep:.6} m must stay < 1.0 mm"
	);
}

#[test]
fn fixed_cantilever_accuracy_reaction_force_and_breakage() {
	let mut world = PhysicsWorld::new();
	let g = 9.81_f32;
	world.set_acceleration_field(Vec3::new(0.0, -g, 0.0));
	let mut s = *world.settings();
	s.set_sleeping(false);
	world.set_settings(s);

	let anchor = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 6.0, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.3),
			},
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();
	let beam = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(1.5, 6.0, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::new(1.0, 0.2, 0.2),
			},
			mass: 15.0,
			..Default::default()
		})
		.unwrap();
	let pa0 = *world.body(anchor).unwrap().pose;
	let pb0 = *world.body(beam).unwrap().pose;
	let world_mid = (pa0.position + pb0.position) * 0.5;
	let jh = world
		.create_joint(
			JointDesc::fixed(anchor, beam)
				.with_anchors(
					pa0.inverse_transform_point(world_mid),
					pb0.inverse_transform_point(world_mid),
				)
				.with_collide_connected(false)
				.with_break_force(300.0, 1e10),
		)
		.unwrap();

	for _ in 0..60 {
		world.step(1.0 / 60.0);
		assert!(
			!world.joint(jh).unwrap().common.is_broken,
			"beam must support its own weight"
		);
	}

	let j = world.joint(jh).unwrap();
	let pa = world.body(anchor).unwrap().pose;
	let pb = world.body(beam).unwrap().pose;
	let anchor_err =
		(pa.transform_point(j.common.local_anchor_a) - pb.transform_point(j.common.local_anchor_b)).length();
	let angle_err = pb.orientation.angle_between(Quat::IDENTITY);
	let rf = j.common.reaction_force(1.0 / 60.0);
	let expected_weight = 15.0 * g;
	let rf_err = (rf - expected_weight).abs() / expected_weight;
	assert!(anchor_err < 0.001, "fixed anchor sag {anchor_err}");
	assert!(angle_err < 0.003, "fixed angular sag {angle_err}");
	assert!(rf_err < 0.05, "reaction force {rf} vs weight {expected_weight}");

	let _drop_ball = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(2.2, 7.5, 0.0)),
			shape: Shape::Sphere { radius: 0.4 },
			mass: 25.0,
			..Default::default()
		})
		.unwrap();
	let mut broke = false;
	for _ in 0..90 {
		world.step(1.0 / 60.0);
		if !world.last_joint_break_events().is_empty() {
			broke = true;
			break;
		}
	}
	assert!(broke && world.joint(jh).unwrap().common.is_broken);
}

#[test]
fn revolute_hinge_tilt_limits_motor_and_prismatic_cantilever() {
	let mut world = PhysicsWorld::new();
	world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
	let mut s = *world.settings();
	s.set_sleeping(false);
	world.set_settings(s);

	let rev_base = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(-4.0, 5.0, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.25),
			},
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();
	let rev_arm = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(-2.5, 5.0, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::new(1.0, 0.15, 0.15),
			},
			mass: 2.0,
			linear_damping: 0.0,
			angular_damping: 0.0,
			..Default::default()
		})
		.unwrap();
	let _j_rev = world
		.create_joint(
			JointDesc::revolute(rev_base, rev_arm, Vec3::Z, Vec3::Z)
				.with_anchors(Vec3::ZERO, Vec3::new(-1.5, 0.0, 0.0))
				.with_collide_connected(false)
				.with_motor(3.0, 100.0)
				.with_limits(-0.5, 0.8),
		)
		.unwrap();

	let rail = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(4.0, 5.0, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::new(2.0, 0.15, 0.15),
			},
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();
	let slider = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(5.5, 6.2, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.35),
			},
			mass: 4.0,
			..Default::default()
		})
		.unwrap();
	let _j_pris = world
		.create_joint(
			JointDesc::prismatic(rail, slider, Vec3::X)
				.with_anchors(Vec3::new(0.0, 1.2, 0.0), Vec3::ZERO)
				.with_collide_connected(false)
				.with_limits(-1.6, 1.6)
				.with_motor(1.5, 60.0),
		)
		.unwrap();

	for _ in 0..90 {
		world
			.body_mut(rev_arm)
			.unwrap()
			.apply_torque(Vec3::new(5.0, 0.0, 0.0))
			.unwrap();
		world.step(1.0 / 60.0);
	}

	let arm_pose = world.body(rev_arm).unwrap().pose;
	let arm_axis = arm_pose.orientation * Vec3::Z;
	let tilt_err = arm_axis.cross(Vec3::Z).length();
	assert!(
		tilt_err < 0.005,
		"revolute hinge axis must resist perpendicular tilt: err={tilt_err}"
	);
	let arm_dir = arm_pose.orientation * Vec3::X;
	let angle = arm_dir.y.atan2(arm_dir.x);
	assert!(
		(0.70..=0.83).contains(&angle),
		"revolute limit should stop near 0.8 rad, got {angle}"
	);

	let slider_pose = world.body(slider).unwrap().pose;
	let off_axis_sag = (slider_pose.position.y - 6.2).abs() + slider_pose.position.z.abs();
	let slider_rot_err = slider_pose.orientation.angle_between(Quat::IDENTITY);
	assert!(off_axis_sag < 0.002, "prismatic off-axis sag {off_axis_sag}");
	assert!(slider_rot_err < 0.003, "prismatic twist {slider_rot_err}");
	assert!(
		slider_pose.position.x <= 5.65,
		"prismatic upper limit exceeded: {}",
		slider_pose.position.x
	);
}

#[test]
fn spring_equilibrium_and_conetwist_limits_and_cleanup() {
	let mut world = PhysicsWorld::new();
	let g = 9.81_f32;
	world.set_acceleration_field(Vec3::new(0.0, -g, 0.0));
	let mut s = *world.settings();
	s.set_sleeping(false);
	world.set_settings(s);

	let top = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(-3.0, 10.0, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.2),
			},
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();
	let bob = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(-3.0, 8.0, 0.0)),
			shape: Shape::Sphere { radius: 0.3 },
			mass: 2.0,
			linear_damping: 0.0,
			..Default::default()
		})
		.unwrap();
	let j_sp = world
		.create_joint(JointDesc::spring(top, bob, 2.0, 100.0, 12.0).with_collide_connected(false))
		.unwrap();

	let ct_top = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(3.0, 10.0, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.2),
			},
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();
	let ct_pend = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(3.0, 8.0, 0.0)),
			shape: Shape::Capsule {
				radius: 0.2,
				height: 1.0,
			},
			mass: 2.0,
			linear_velocity: Vec3::new(6.0, 0.0, 0.0),
			angular_velocity: Vec3::new(0.0, 6.0, 0.0),
			..Default::default()
		})
		.unwrap();
	let _j_ct = world
		.create_joint(
			JointDesc::cone_twist(ct_top, ct_pend, Vec3::NEG_Y, Vec3::NEG_Y)
				.with_anchors(Vec3::ZERO, Vec3::new(0.0, 2.0, 0.0))
				.with_swing_limit(0.5)
				.with_twist_limits(-0.3, 0.3)
				.with_collide_connected(false),
		)
		.unwrap();

	let mut max_swing = 0.0_f32;
	for _ in 0..360 {
		world.step(1.0 / 60.0);
		let q_p = world.body(ct_pend).unwrap().pose.orientation;
		let u_a = Vec3::NEG_Y;
		let u_b = q_p * Vec3::NEG_Y;
		max_swing = max_swing.max(u_a.dot(u_b).clamp(-1.0, 1.0).acos());
	}

	let eq_len = 10.0 - world.body(bob).unwrap().pose.position.y;
	let expected_eq = 2.0 + (2.0 * g) / 100.0;
	assert!(
		(eq_len - expected_eq).abs() / expected_eq < 0.015,
		"spring eq length {eq_len:.4} vs Hooke {expected_eq:.4}"
	);
	assert!(max_swing <= 0.52, "cone-twist swing limit 0.5 exceeded: {max_swing}");

	world.destroy_body(bob).unwrap();
	assert_eq!(world.joint_count(), 1);
	assert!(world.joint(j_sp).is_err());
}

#[test]
fn rope_slack_applies_zero_force_and_preserves_free_fall() {
	let mut world = PhysicsWorld::new();
	world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
	let mut s = *world.settings();
	s.set_sleeping(false);
	world.set_settings(s);

	let anchor = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 10.0, 0.0)),
			shape: Shape::Sphere { radius: 0.1 },
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();
	let bob = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 8.0, 0.0)),
			shape: Shape::Sphere { radius: 0.2 },
			mass: 2.0,
			linear_damping: 0.0,
			..Default::default()
		})
		.unwrap();
	let free_twin = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(5.0, 8.0, 0.0)),
			shape: Shape::Sphere { radius: 0.2 },
			mass: 2.0,
			linear_damping: 0.0,
			..Default::default()
		})
		.unwrap();

	let jh = world
		.create_joint(JointDesc::rope(anchor, bob, 5.0).with_collide_connected(false))
		.unwrap();

	for _ in 0..30 {
		world.step(1.0 / 60.0);
		assert_eq!(
			world.joint(jh).unwrap().common.applied_impulse_linear,
			0.0,
			"slack rope must apply zero impulse"
		);
	}

	let bob_y = world.body(bob).unwrap().pose.position.y;
	let twin_y = world.body(free_twin).unwrap().pose.position.y;
	assert!(
		(bob_y - twin_y).abs() < 1e-5,
		"slack rope disturbed free fall: bob_y={bob_y}, twin_y={twin_y}"
	);
}

#[test]
fn rope_rigid_pendulum_enforces_max_length_unilaterally() {
	let mut world = PhysicsWorld::new();
	world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
	let mut s = *world.settings();
	s.set_sleeping(false);
	world.set_settings(s);

	let l = 3.0_f32;
	let anchor = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 10.0, 0.0)),
			shape: Shape::Sphere { radius: 0.1 },
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();
	let bob = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(l, 10.0, 0.0)),
			shape: Shape::Sphere { radius: 0.2 },
			mass: 2.0,
			linear_damping: 0.0,
			angular_damping: 0.0,
			..Default::default()
		})
		.unwrap();

	let jh = world
		.create_joint(JointDesc::rope(anchor, bob, l).with_collide_connected(false))
		.unwrap();

	let mut max_dist = 0.0_f32;
	let mut min_x = l;
	for _ in 0..360 {
		world.step(1.0 / 120.0);
		let p = world.body(bob).unwrap().pose.position;
		let dist = (p - Vec3::new(0.0, 10.0, 0.0)).length();
		max_dist = max_dist.max(dist);
		min_x = min_x.min(p.x);
		if let JointKind::Rope {
			accumulated_impulse, ..
		} = world.joint(jh).unwrap().kind
		{
			assert!(
				accumulated_impulse <= 1e-6,
				"rope produced positive (pushing) impulse: {accumulated_impulse}"
			);
		}
	}

	assert!(
		max_dist <= l + 1e-3,
		"rigid rope stretched beyond max_length: max_dist={max_dist} > {l}"
	);
	assert!(min_x < -1.0, "pendulum did not swing across vertical: min_x={min_x}");
}

#[test]
fn rope_elastic_mode_damps_drop_without_instability() {
	let mut world = PhysicsWorld::new();
	let g = 9.81_f32;
	world.set_acceleration_field(Vec3::new(0.0, -g, 0.0));
	let mut s = *world.settings();
	s.set_sleeping(false);
	world.set_settings(s);

	let anchor = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 10.0, 0.0)),
			shape: Shape::Sphere { radius: 0.1 },
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();
	let bob = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 8.5, 0.0)),
			shape: Shape::Sphere { radius: 0.25 },
			mass: 2.0,
			linear_damping: 0.0,
			..Default::default()
		})
		.unwrap();

	let max_len = 3.0_f32;
	let stiffness = 400.0_f32;
	let damping = 40.0_f32;
	let _jh = world
		.create_joint(
			JointDesc::rope(anchor, bob, max_len)
				.with_stiffness_damping(stiffness, damping)
				.with_collide_connected(false),
		)
		.unwrap();

	for _ in 0..360 {
		world.step(1.0 / 60.0);
		let b = world.body(bob).unwrap();
		assert!(b.pose.position.is_finite(), "elastic rope produced non-finite position");
		assert!(
			b.motion.linear_velocity.is_finite(),
			"elastic rope produced non-finite velocity"
		);
	}

	let dist = 10.0 - world.body(bob).unwrap().pose.position.y;
	let expected_eq = max_len + (2.0 * g) / stiffness;
	assert!(
		(dist - expected_eq).abs() < 0.05,
		"elastic rope did not settle near equilibrium {expected_eq:.4}: got {dist:.4}"
	);
}

#[test]
fn rope_set_max_length_wakes_sleeping_body_and_reels_in() {
	let mut world = PhysicsWorld::new();
	world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));

	let anchor = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 10.0, 0.0)),
			shape: Shape::Sphere { radius: 0.1 },
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();
	let bob = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 5.0, 0.0)),
			shape: Shape::Sphere { radius: 0.2 },
			mass: 1.5,
			..Default::default()
		})
		.unwrap();

	let jh = world
		.create_joint(JointDesc::rope(anchor, bob, 5.0).with_collide_connected(false))
		.unwrap();

	for _ in 0..300 {
		world.step(1.0 / 60.0);
		if world.body(bob).unwrap().is_sleeping() {
			break;
		}
	}
	assert!(
		world.body(bob).unwrap().is_sleeping(),
		"hanging rope bob should fall asleep before reel-in"
	);

	world.joint_mut(jh).unwrap().set_rope_max_length(3.0).unwrap();
	assert!(
		!world.body(bob).unwrap().is_sleeping(),
		"set_rope_max_length must wake sleeping endpoint"
	);

	for _ in 0..120 {
		world.step(1.0 / 60.0);
	}
	let dist = (Vec3::new(0.0, 10.0, 0.0) - world.body(bob).unwrap().pose.position).length();
	assert!(dist <= 3.05, "bob was not reeled in to new max_length 3.0: dist={dist}");
}

#[test]
fn rope_breakage_emits_event_and_releases_body() {
	let mut world = PhysicsWorld::new();
	world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
	let mut s = *world.settings();
	s.set_sleeping(false);
	world.set_settings(s);

	let anchor = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 10.0, 0.0)),
			shape: Shape::Sphere { radius: 0.1 },
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();
	let heavy_bob = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 7.0, 0.0)),
			shape: Shape::Sphere { radius: 0.3 },
			mass: 20.0,
			..Default::default()
		})
		.unwrap();

	let jh = world
		.create_joint(
			JointDesc::rope(anchor, heavy_bob, 3.0)
				.with_break_force(50.0, 1.0e6)
				.with_collide_connected(false),
		)
		.unwrap();

	let mut broke = false;
	for _ in 0..60 {
		world.step(1.0 / 60.0);
		let events = world.last_joint_break_events();
		if events.iter().any(|ev| ev.joint == jh) {
			broke = true;
			break;
		}
	}
	assert!(broke, "expected JointBreakEvent for overloaded rope");
	assert!(world.joint(jh).unwrap().common.is_broken);

	let y_at_break = world.body(heavy_bob).unwrap().pose.position.y;
	for _ in 0..30 {
		world.step(1.0 / 60.0);
	}
	let y_after = world.body(heavy_bob).unwrap().pose.position.y;
	assert!(
		y_after < y_at_break - 1.0,
		"body did not fall freely after rope broke: y_at_break={y_at_break}, y_after={y_after}"
	);
}

#[cfg(feature = "serde")]
#[test]
fn rope_snapshot_roundtrip_preserves_determinism() {
	use baryon_dynamics::WorldSnapshot;

	let mut world = PhysicsWorld::new();
	world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
	let anchor = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 10.0, 0.0)),
			shape: Shape::Sphere { radius: 0.1 },
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();
	let bob = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(2.5, 9.0, 0.0)),
			shape: Shape::Sphere { radius: 0.25 },
			mass: 2.0,
			..Default::default()
		})
		.unwrap();
	let _jh = world
		.create_joint(
			JointDesc::rope(anchor, bob, 3.0)
				.with_stiffness_damping(500.0, 25.0)
				.with_collide_connected(false),
		)
		.unwrap();

	for _ in 0..45 {
		world.step(1.0 / 60.0);
	}

	let snap = world.save_snapshot();
	let json = serde_json::to_string(&snap).unwrap();
	let decoded: WorldSnapshot = serde_json::from_str(&json).unwrap();
	let mut restored = PhysicsWorld::new();
	restored.load_snapshot(&decoded);

	for _ in 0..60 {
		world.step(1.0 / 60.0);
		restored.step(1.0 / 60.0);
	}

	let b_orig = world.body(bob).unwrap();
	let b_rest = restored.body(bob).unwrap();
	assert_eq!(b_orig.pose.position.to_array(), b_rest.pose.position.to_array());
	assert_eq!(
		b_orig.motion.linear_velocity.to_array(),
		b_rest.motion.linear_velocity.to_array()
	);
}
