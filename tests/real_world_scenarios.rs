// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

//! Real-world multi-system integration scenarios and scaling benchmarks via `baryon`.

#![forbid(unsafe_code)]

mod common;

use baryon::collision::{CompoundChild, HeightfieldData, StaticMeshData};
use baryon::math::{Pose, Quat, Vec3};
use baryon::world::{ContactFilter, ContactFilterContext, ContactModify, ContactModifyContext};
use baryon::{BodyDesc, BodyHandle, BodyType, CollisionEvent, JointDesc, PhysicsWorld, Shape};
use common::{
	DT, ProfileSummary, add_dynamic_box, add_dynamic_sphere, add_static_box, assert_worlds_bit_identical,
	measure_profile_summary, world_with_threads,
};
use std::sync::Arc;

fn median_of_3(mut vals: [f64; 3]) -> f64 {
	vals.sort_by(f64::total_cmp);
	vals[1]
}

fn default_gravity_world(threads: usize) -> PhysicsWorld {
	let mut w = world_with_threads(threads);
	w.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
	w
}

#[test]
#[ignore = "heavy 10k-body scaling benchmark; run with cargo test --release -- --ignored"]
fn s1_10k_box_drop_broadphase_integrator_scaling_and_determinism() {
	let build = |threads: usize| {
		let mut w = default_gravity_world(threads);
		let mut settings = *w.settings();
		settings.set_sleeping(false);
		w.set_settings(settings);

		add_static_box(&mut w, Vec3::new(0.0, -0.5, 0.0), Vec3::new(60.0, 0.5, 60.0));
		for ix in 0..25 {
			for iy in 0..20 {
				for iz in 0..20 {
					let idx = (ix * 400 + iy * 20 + iz) as f32;
					let pos = Vec3::new(
						(ix as f32 - 12.0) * 0.86,
						(iy as f32).mul_add(0.86, 0.5),
						(iz as f32 - 9.5) * 0.86,
					);
					w.create_body(BodyDesc {
						pose: Pose::from_position(pos),
						shape: Shape::Box {
							half_extents: Vec3::splat(0.42),
						},
						body_type: BodyType::Dynamic,
						mass: 1.0,
						use_ccd: false,
						linear_velocity: Vec3::new((idx * 0.37).sin() * 0.6, -0.5, (idx * 0.53).cos() * 0.6),
						angular_velocity: Vec3::new((idx * 0.19).cos() * 0.8, (idx * 0.29).sin() * 0.8, 0.3),
						..Default::default()
					})
					.unwrap();
				}
			}
		}
		assert_eq!(w.body_count(), 10_001);
		w
	};

	let run_trials = |threads: usize| -> ([ProfileSummary; 3], PhysicsWorld) {
		let mut summaries = [ProfileSummary::default(); 3];
		let mut final_world = None;
		for slot in &mut summaries {
			let mut w = build(threads);
			*slot = measure_profile_summary(&mut w, 2, 8, DT);
			final_world = Some(w);
		}
		(summaries, final_world.unwrap())
	};

	let (t1_trials, w1) = run_trials(1);
	let (t4_trials, w4) = run_trials(4);

	assert!(t1_trials[0].max_broadphase_pairs > 5_000 && t4_trials[0].max_broadphase_pairs > 5_000);
	assert_worlds_bit_identical(&w1, &w4);

	let t1_bp = median_of_3([
		t1_trials[0].broadphase_median_ms,
		t1_trials[1].broadphase_median_ms,
		t1_trials[2].broadphase_median_ms,
	]);
	let t4_bp = median_of_3([
		t4_trials[0].broadphase_median_ms,
		t4_trials[1].broadphase_median_ms,
		t4_trials[2].broadphase_median_ms,
	]);
	let t1_integ = median_of_3([
		t1_trials[0].integrator_median_ms,
		t1_trials[1].integrator_median_ms,
		t1_trials[2].integrator_median_ms,
	]);
	let t4_integ = median_of_3([
		t4_trials[0].integrator_median_ms,
		t4_trials[1].integrator_median_ms,
		t4_trials[2].integrator_median_ms,
	]);
	#[cfg(not(debug_assertions))]
	{
		assert!(t4_bp < t1_bp, "broadphase t4={t4_bp} vs t1={t1_bp}");
		assert!(t4_integ < t1_integ, "integrator t4={t4_integ} vs t1={t1_integ}");
	}
	let _ = (t1_bp, t4_bp, t1_integ, t4_integ);
}

#[test]
#[ignore = "heavy 4k-box single-island solver benchmark; run with --release -- --ignored"]
fn s2_single_island_graph_coloring_solver_scaling_and_determinism() {
	let build = |threads: usize| {
		let mut w = default_gravity_world(threads);
		let mut settings = *w.settings();
		settings.set_sleeping(false);
		w.set_settings(settings);

		add_static_box(&mut w, Vec3::new(0.0, -0.5, 0.0), Vec3::new(50.0, 0.5, 50.0));
		for ix in 0..25 {
			for iy in 0..10 {
				for iz in 0..16 {
					let pos = Vec3::new(
						(ix as f32 - 12.0) * 0.99,
						(iy as f32).mul_add(0.99, 0.49),
						(iz as f32 - 7.5) * 0.99,
					);
					w.create_body(BodyDesc {
						pose: Pose::from_position(pos),
						shape: Shape::Box {
							half_extents: Vec3::splat(0.5),
						},
						body_type: BodyType::Dynamic,
						mass: 1.0,
						use_ccd: false,
						..Default::default()
					})
					.unwrap();
				}
			}
		}
		assert_eq!(w.body_count(), 4_001);
		for _ in 0..3 {
			w.step(DT);
		}
		w
	};

	let run_trials = |threads: usize| -> ([ProfileSummary; 3], PhysicsWorld) {
		let mut summaries = [ProfileSummary::default(); 3];
		let mut final_world = None;
		for slot in &mut summaries {
			let mut w = build(threads);
			*slot = measure_profile_summary(&mut w, 2, 8, DT);
			final_world = Some(w);
		}
		(summaries, final_world.unwrap())
	};

	let (t1_trials, w1) = run_trials(1);
	let (t4_trials, w4) = run_trials(4);

	assert_eq!(t1_trials[0].min_island_count, 1);
	assert_eq!(t1_trials[0].max_island_count, 1);
	assert_eq!(t4_trials[0].min_island_count, 1);
	assert_eq!(t4_trials[0].max_island_count, 1);
	assert!(t1_trials[0].max_contact_count > 2_000);
	assert_worlds_bit_identical(&w1, &w4);

	let t1_solver = median_of_3([
		t1_trials[0].solver_median_ms,
		t1_trials[1].solver_median_ms,
		t1_trials[2].solver_median_ms,
	]);
	let t4_solver = median_of_3([
		t4_trials[0].solver_median_ms,
		t4_trials[1].solver_median_ms,
		t4_trials[2].solver_median_ms,
	]);
	#[cfg(not(debug_assertions))]
	{
		assert!(t4_solver < t1_solver, "solver t4={t4_solver} vs t1={t1_solver}");
	}
	let _ = (t1_solver, t4_solver);
}

#[test]
fn s3_high_rpm_spinning_turbine_vs_thin_wall_ccd() {
	let build = |threads: usize| {
		let mut w = world_with_threads(threads);
		w.set_acceleration_field(Vec3::ZERO);

		let wall = add_static_box(&mut w, Vec3::new(0.95, 0.0, 0.0), Vec3::new(0.04, 1.5, 1.5));
		let blade_shape = Shape::compound(vec![
			CompoundChild::new(
				Shape::Box {
					half_extents: Vec3::new(1.25, 0.05, 0.05),
				},
				Pose::IDENTITY,
			),
			CompoundChild::new(
				Shape::Box {
					half_extents: Vec3::new(0.05, 0.05, 1.25),
				},
				Pose::IDENTITY,
			),
		]);

		let turbine = w
			.create_body(BodyDesc {
				pose: Pose::new(Vec3::ZERO, Quat::from_rotation_y(-0.7)),
				shape: blade_shape,
				body_type: BodyType::Dynamic,
				mass: 3.0,
				linear_damping: 0.0,
				angular_damping: 0.0,
				use_ccd: true,
				linear_velocity: Vec3::new(0.01, 0.0, 0.0),
				angular_velocity: Vec3::new(0.0, 120.0, 0.0),
				..Default::default()
			})
			.unwrap();

		(w, wall, turbine)
	};

	let (mut w1, wall1, turb1) = build(1);
	let (mut w4, _wall4, _turb4) = build(4);

	let mut hit_detected = false;
	let mut min_wy = f32::MAX;
	for _ in 0..10 {
		w1.step(DT);
		w4.step(DT);
		min_wy = min_wy.min(w1.body(turb1).unwrap().motion.angular_velocity.y);
		if !w1.contacts_for_body(wall1).is_empty()
			|| w1.last_collision_events().iter().any(|ev| {
				matches!(
					ev,
					CollisionEvent::CollisionEnter { body_a, body_b, .. }
						if (*body_a == turb1 && *body_b == wall1) || (*body_a == wall1 && *body_b == turb1)
				)
			}) {
			hit_detected = true;
		}
	}

	assert!(hit_detected || min_wy < 115.0);
	assert_worlds_bit_identical(&w1, &w4);
}

#[test]
fn s4_factory_conveyor_belt_and_selective_gate() {
	struct SelectiveGateFilter {
		allowed_crate: BodyHandle,
		gate: BodyHandle,
	}
	impl ContactFilter for SelectiveGateFilter {
		fn should_collide(&self, ctx: &ContactFilterContext<'_>) -> bool {
			!((ctx.body_a == self.allowed_crate && ctx.body_b == self.gate)
				|| (ctx.body_a == self.gate && ctx.body_b == self.allowed_crate))
		}
	}

	struct ConveyorBeltModify {
		belt: BodyHandle,
	}
	impl ContactModify for ConveyorBeltModify {
		fn modify_contacts(&self, ctx: &mut ContactModifyContext<'_>) -> bool {
			if ctx.manifold.body_a == self.belt || ctx.manifold.body_b == self.belt {
				let sign = if ctx.manifold.body_a == self.belt { -1.0 } else { 1.0 };
				ctx.manifold.tangent_velocity = Vec3::new(4.5 * sign, 0.0, 0.0);
				ctx.manifold.set_friction_override(Some(0.95));
			}
			true
		}
	}

	let setup = |threads: usize| {
		let mut w = default_gravity_world(threads);
		let belt = add_static_box(&mut w, Vec3::new(0.0, -0.5, 0.0), Vec3::new(20.0, 0.5, 4.0));
		let gate = add_static_box(&mut w, Vec3::new(0.0, 1.0, 0.0), Vec3::new(0.25, 1.0, 4.0));

		let crate_pass = add_dynamic_box(&mut w, Vec3::new(-3.0, 0.45, -1.5), Vec3::splat(0.4), 1.0);
		let crate_stop = add_dynamic_box(&mut w, Vec3::new(-3.0, 0.45, 1.5), Vec3::splat(0.4), 1.0);
		let sensor = w
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(2.0, 0.7, -1.5)),
				shape: Shape::Box {
					half_extents: Vec3::new(0.5, 0.8, 0.8),
				},
				body_type: BodyType::Static,
				is_trigger: true,
				..Default::default()
			})
			.unwrap();

		w.set_contact_filter(Some(Box::new(SelectiveGateFilter {
			allowed_crate: crate_pass,
			gate,
		})));
		w.set_contact_modify(Some(Box::new(ConveyorBeltModify { belt })));
		(w, crate_pass, crate_stop, sensor)
	};

	let (mut w1, pass1, stop1, sensor1) = setup(1);
	let (mut w4, _pass4, _stop4, _sensor4) = setup(4);

	let mut triggered = false;
	for _ in 0..120 {
		w1.step(DT);
		w4.step(DT);
		for ev in w1.last_collision_events() {
			if let CollisionEvent::TriggerEnter { body_a, body_b } = *ev
				&& ((body_a == pass1 && body_b == sensor1) || (body_a == sensor1 && body_b == pass1))
			{
				triggered = true;
			}
		}
	}

	assert!(triggered);
	assert!(w1.body(pass1).unwrap().pose.position.x > 1.5);
	assert!(w1.body(stop1).unwrap().pose.position.x < -0.2);
	assert_worlds_bit_identical(&w1, &w4);
}

#[test]
fn s5_autonomous_rover_on_heightfield() {
	let build_terrain = || {
		let nx = 24usize;
		let nz = 16usize;
		let mut heights = Vec::with_capacity(nx * nz);
		for _z in 0..nz {
			for x in 0..nx {
				heights.push(0.15 * (x as f32 * 0.4).sin());
			}
		}
		Arc::new(HeightfieldData::new(nx, nz, 1.0, heights, true))
	};

	let setup = |threads: usize| {
		let mut w = default_gravity_world(threads);
		w.create_body(BodyDesc {
			pose: Pose::IDENTITY,
			shape: Shape::Heightfield(build_terrain()),
			body_type: BodyType::Static,
			friction: 0.9,
			..Default::default()
		})
		.unwrap();

		let chassis = add_dynamic_box(&mut w, Vec3::new(-5.0, 1.5, 0.0), Vec3::new(1.0, 0.25, 0.6), 8.0);
		let wheel_offsets = [
			Vec3::new(-0.8, -0.45, -0.75),
			Vec3::new(-0.8, -0.45, 0.75),
			Vec3::new(0.8, -0.45, -0.75),
			Vec3::new(0.8, -0.45, 0.75),
		];

		for off in wheel_offsets {
			let wheel = w
				.create_body(BodyDesc {
					pose: Pose::from_position(Vec3::new(-5.0, 1.5, 0.0) + off),
					shape: Shape::Sphere { radius: 0.35 },
					body_type: BodyType::Dynamic,
					mass: 1.5,
					friction: 1.0,
					..Default::default()
				})
				.unwrap();
			w.create_joint(
				JointDesc::revolute(chassis, wheel, Vec3::Z, Vec3::Z)
					.with_anchors(off, Vec3::ZERO)
					.with_collide_connected(false)
					.with_motor(-12.0, 150.0),
			)
			.unwrap();
			w.create_joint(
				JointDesc::spring(chassis, wheel, 0.3, 120.0, 8.0)
					.with_anchors(off + Vec3::new(0.0, 0.3, 0.0), Vec3::ZERO)
					.with_collide_connected(false),
			)
			.unwrap();
		}

		(w, chassis)
	};

	let (mut w1, chassis1) = setup(1);
	let (mut w4, _chassis4) = setup(4);

	for _ in 0..90 {
		w1.step(DT);
		w4.step(DT);
	}

	let final_x = w1.body(chassis1).unwrap().pose.position.x;
	assert!(final_x > -4.5, "motorized rover did not advance: x={final_x}");
	assert_worlds_bit_identical(&w1, &w4);
}

#[test]
fn s6_domino_chain_and_breakable_bridge() {
	let setup = |threads: usize| {
		let mut w = default_gravity_world(threads);
		add_static_box(&mut w, Vec3::new(0.0, -0.5, 0.0), Vec3::new(15.0, 0.5, 10.0));

		let mut dominoes = Vec::new();
		for i in 0..6 {
			let d = add_dynamic_box(
				&mut w,
				Vec3::new((i as f32).mul_add(0.75, -3.0), 0.8, 0.0),
				Vec3::new(0.1, 0.8, 0.4),
				1.5,
			);
			dominoes.push(d);
		}

		let bridge_anchor = add_static_box(&mut w, Vec3::new(2.2, 2.0, 0.0), Vec3::splat(0.25));
		let bridge_plank = add_dynamic_box(&mut w, Vec3::new(1.6, 0.9, 0.0), Vec3::new(0.6, 0.12, 0.5), 4.0);
		let j_fixed = w
			.create_joint(
				JointDesc::fixed(bridge_anchor, bridge_plank)
					.with_collide_connected(false)
					.with_break_force(30.0, 30.0),
			)
			.unwrap();
		let j_dist = w
			.create_joint(
				JointDesc::distance(bridge_anchor, bridge_plank, 1.25)
					.with_collide_connected(false)
					.with_break_impulse(1.0),
			)
			.unwrap();

		w.body_mut(dominoes[0])
			.unwrap()
			.apply_angular_impulse(Vec3::new(0.0, 0.0, -5.0))
			.unwrap();
		(w, j_fixed, j_dist, dominoes[5])
	};

	let (mut w1, jf1, jd1, last_dom1) = setup(1);
	let (mut w4, _jf4, _jd4, _last_dom4) = setup(4);

	let mut saw_break = false;
	for _ in 0..45 {
		w1.step(DT);
		w4.step(DT);
		if !w1.last_joint_break_events().is_empty() {
			saw_break = true;
		}
	}
	assert_worlds_bit_identical(&w1, &w4);

	#[cfg(feature = "serde")]
	let mid_snap = w1.save_snapshot();

	for _ in 0..45 {
		w1.step(DT);
		w4.step(DT);
		if !w1.last_joint_break_events().is_empty() {
			saw_break = true;
		}
	}
	assert_worlds_bit_identical(&w1, &w4);

	#[cfg(feature = "serde")]
	{
		let mut replay = world_with_threads(1);
		replay.load_snapshot(&mid_snap);
		for _ in 0..45 {
			replay.step(DT);
		}
		assert_worlds_bit_identical(&w1, &replay);
	}

	assert!(
		saw_break && (w1.joint(jf1).unwrap().common.is_broken || w1.joint(jd1).unwrap().common.is_broken),
		"breakable bridge should break"
	);
	let last_v = w1.body(last_dom1).unwrap();
	assert!(last_v.pose.position.y < 0.75 || last_v.pose.orientation.z.abs() > 0.1);
}

#[test]
fn s7_pinball_table_ccd_bumpers_and_triggers() {
	struct OneWayGateFilter {
		ball: BodyHandle,
		gate: BodyHandle,
	}
	impl ContactFilter for OneWayGateFilter {
		fn should_collide(&self, ctx: &ContactFilterContext<'_>) -> bool {
			let is_pair = (ctx.body_a == self.ball && ctx.body_b == self.gate)
				|| (ctx.body_a == self.gate && ctx.body_b == self.ball);
			if is_pair {
				let ball_vx = if ctx.body_a == self.ball {
					ctx.motion_a.linear_velocity.x
				} else {
					ctx.motion_b.linear_velocity.x
				};
				ball_vx < 0.0
			} else {
				true
			}
		}
	}

	struct BumperRestitutionModify {
		bumper: BodyHandle,
	}
	impl ContactModify for BumperRestitutionModify {
		fn modify_contacts(&self, ctx: &mut ContactModifyContext<'_>) -> bool {
			if ctx.manifold.body_a == self.bumper || ctx.manifold.body_b == self.bumper {
				ctx.manifold.set_restitution_override(Some(0.95));
			}
			true
		}
	}

	let setup = |threads: usize| {
		let mut w = world_with_threads(threads);
		w.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));

		add_static_box(&mut w, Vec3::new(0.0, -0.5, 0.0), Vec3::new(10.0, 0.5, 10.0));
		let bumper = w
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(0.0, 0.4, 0.0)),
				shape: Shape::Cylinder {
					radius: 0.6,
					half_height: 0.5,
				},
				body_type: BodyType::Static,
				restitution: 0.0,
				..Default::default()
			})
			.unwrap();
		let gate = add_static_box(&mut w, Vec3::new(-2.0, 0.4, 0.0), Vec3::new(0.1, 0.5, 1.5));

		let hub = add_static_box(&mut w, Vec3::new(2.0, 0.4, 0.0), Vec3::splat(0.15));
		let flipper = w
			.create_body(BodyDesc {
				pose: Pose::new(Vec3::new(2.0, 0.4, 0.0), Quat::from_rotation_y(-0.5)),
				shape: Shape::Box {
					half_extents: Vec3::new(0.9, 0.15, 0.1),
				},
				body_type: BodyType::Dynamic,
				mass: 2.0,
				use_ccd: true,
				angular_velocity: Vec3::new(0.0, 80.0, 0.0),
				..Default::default()
			})
			.unwrap();
		w.create_joint(
			JointDesc::revolute(hub, flipper, Vec3::Y, Vec3::Y)
				.with_collide_connected(false)
				.with_motor(80.0, 500.0),
		)
		.unwrap();

		let trigger = w
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(-1.0, 0.4, 0.0)),
				shape: Shape::Box {
					half_extents: Vec3::new(0.4, 0.5, 1.5),
				},
				body_type: BodyType::Static,
				is_trigger: true,
				..Default::default()
			})
			.unwrap();
		let ball = w
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(-3.0, 0.35, 0.0)),
				shape: Shape::Sphere { radius: 0.35 },
				body_type: BodyType::Dynamic,
				mass: 1.0,
				restitution: 0.0,
				linear_damping: 0.0,
				linear_velocity: Vec3::new(8.0, 0.0, 0.0),
				..Default::default()
			})
			.unwrap();

		w.set_contact_filter(Some(Box::new(OneWayGateFilter { ball, gate })));
		w.set_contact_modify(Some(Box::new(BumperRestitutionModify { bumper })));
		(w, ball, trigger)
	};

	let (mut w1, ball1, trig1) = setup(1);
	let (mut w4, _ball4, _trig4) = setup(4);

	let mut raycast_saw_ball = false;
	let mut saw_trigger_enter = false;
	for _ in 0..90 {
		w1.step(DT);
		w4.step(DT);
		if w1
			.raycast_all(Vec3::new(-1.0, 3.0, 0.0), Vec3::NEG_Y, 5.0, u32::MAX)
			.iter()
			.any(|hit| hit.body == Some(ball1))
		{
			raycast_saw_ball = true;
		}
		for ev in w1.last_collision_events() {
			if let CollisionEvent::TriggerEnter { body_a, body_b } = *ev
				&& ((body_a == ball1 && body_b == trig1) || (body_a == trig1 && body_b == ball1))
			{
				saw_trigger_enter = true;
			}
		}
	}

	assert!(saw_trigger_enter && raycast_saw_ball);
	assert_worlds_bit_identical(&w1, &w4);
}

#[test]
fn s8_articulated_robotic_arm_pick_and_place() {
	let setup = |threads: usize| {
		let mut w = default_gravity_world(threads);
		add_static_box(&mut w, Vec3::new(0.0, -0.5, 0.0), Vec3::new(10.0, 0.5, 10.0));

		let base = add_static_box(&mut w, Vec3::new(0.0, 0.5, 0.0), Vec3::splat(0.4));
		let upper_arm = add_dynamic_box(&mut w, Vec3::new(0.0, 1.5, 0.0), Vec3::new(0.15, 0.6, 0.15), 2.0);
		let forearm = add_dynamic_box(&mut w, Vec3::new(0.6, 2.1, 0.0), Vec3::new(0.5, 0.12, 0.12), 1.5);
		let wrist_sensor = add_dynamic_sphere(&mut w, Vec3::new(1.15, 2.1, 0.0), 0.12, 0.5);

		w.create_joint(
			JointDesc::cone_twist(base, upper_arm, Vec3::Y, Vec3::Y)
				.with_anchors(Vec3::new(0.0, 0.4, 0.0), Vec3::new(0.0, -0.6, 0.0))
				.with_swing_limit(0.6)
				.with_twist_limits(-0.4, 0.4)
				.with_collide_connected(false),
		)
		.unwrap();
		w.create_joint(
			JointDesc::revolute(upper_arm, forearm, Vec3::Z, Vec3::Z)
				.with_anchors(Vec3::new(0.0, 0.6, 0.0), Vec3::new(-0.5, 0.0, 0.0))
				.with_collide_connected(false)
				.with_limits(-1.2, 1.2)
				.with_motor(2.5, 80.0),
		)
		.unwrap();
		w.body_mut(wrist_sensor)
			.unwrap()
			.set_parent(Some(forearm), Vec3::new(0.55, 0.0, 0.0), Quat::IDENTITY)
			.unwrap();

		let obstacle = add_static_box(&mut w, Vec3::new(2.5, 0.5, 0.0), Vec3::splat(0.4));
		(w, wrist_sensor, obstacle)
	};

	let (mut w1, wrist1, obs1) = setup(1);
	let (mut w4, _wrist4, _obs4) = setup(4);

	assert!(
		w1.sweep_shape(
			&Shape::Sphere { radius: 0.2 },
			&Pose::from_position(Vec3::new(2.5, 2.0, 0.0)),
			Vec3::Z,
			2.0,
			u32::MAX,
		)
		.is_none()
	);
	let blocked = w1
		.sweep_shape(
			&Shape::Sphere { radius: 0.2 },
			&Pose::from_position(Vec3::new(1.0, 0.5, 0.0)),
			Vec3::X,
			3.0,
			u32::MAX,
		)
		.expect("sweep toward obstacle hits");
	assert_eq!(blocked.body, Some(obs1));

	for _ in 0..60 {
		w1.step(DT);
		w4.step(DT);
	}
	assert!(w1.body(wrist1).unwrap().pose.position.is_finite());
	assert_worlds_bit_identical(&w1, &w4);
}

#[test]
fn s9_multi_feature_stress_determinism_baseline() {
	let build = |threads: usize| {
		let mut w = default_gravity_world(threads);

		let mesh_verts = vec![
			Vec3::new(-12.0, 0.0, -12.0),
			Vec3::new(-12.0, 0.0, 12.0),
			Vec3::new(12.0, 0.0, 12.0),
			Vec3::new(12.0, 0.0, -12.0),
		];
		let mesh_idx = vec![0, 1, 2, 0, 2, 3];
		let mesh = Arc::new(StaticMeshData::new(&mesh_verts, &mesh_idx).unwrap());
		w.create_body(BodyDesc {
			pose: Pose::IDENTITY,
			shape: Shape::StaticMesh(mesh),
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();

		let hf = Arc::new(HeightfieldData::new(6, 6, 1.0, vec![0.3_f32; 36], true));
		w.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(8.0, 0.0, 0.0)),
			shape: Shape::Heightfield(hf),
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();

		add_dynamic_box(&mut w, Vec3::new(-2.0, 2.0, 0.0), Vec3::splat(0.45), 1.5);
		let s1 = add_dynamic_sphere(&mut w, Vec3::new(-1.0, 2.5, 0.5), 0.4, 1.2);
		let c1 = w
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(0.0, 3.0, -0.5)),
				shape: Shape::Capsule {
					radius: 0.25,
					height: 0.7,
				},
				body_type: BodyType::Dynamic,
				mass: 1.5,
				..Default::default()
			})
			.unwrap();
		let hull = w
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(1.2, 2.5, 0.0)),
				shape: Shape::convex_hull(vec![
					Vec3::new(-0.4, -0.4, -0.4),
					Vec3::new(0.4, -0.4, -0.4),
					Vec3::new(0.4, -0.4, 0.4),
					Vec3::new(-0.4, -0.4, 0.4),
					Vec3::new(0.0, 0.6, 0.0),
				]),
				body_type: BodyType::Dynamic,
				mass: 1.8,
				..Default::default()
			})
			.unwrap();
		w.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(2.5, 3.0, 0.0)),
			shape: Shape::compound(vec![
				CompoundChild::new(
					Shape::Box {
						half_extents: Vec3::splat(0.3),
					},
					Pose::IDENTITY,
				),
				CompoundChild::new(
					Shape::Sphere { radius: 0.25 },
					Pose::from_position(Vec3::new(0.0, 0.4, 0.0)),
				),
			]),
			body_type: BodyType::Dynamic,
			mass: 2.0,
			..Default::default()
		})
		.unwrap();

		w.create_joint(
			JointDesc::ball_socket(s1, c1)
				.with_anchors(Vec3::new(0.5, 0.25, -0.5), Vec3::new(-0.5, -0.25, 0.5))
				.with_collide_connected(false),
		)
		.unwrap();
		w.create_joint(JointDesc::distance(c1, hull, 1.3).with_collide_connected(false))
			.unwrap();

		let victim = add_dynamic_box(&mut w, Vec3::new(8.0, 2.0, 0.0), Vec3::splat(0.35), 1.0);
		(w, victim)
	};

	let (mut w1, victim_1) = build(1);
	let (mut w4, victim_4) = build(4);

	for _ in 0..30 {
		w1.step(DT);
		w4.step(DT);
	}
	assert_worlds_bit_identical(&w1, &w4);
	assert_eq!(victim_1, victim_4);

	for _ in 0..30 {
		w1.step(DT);
		w4.step(DT);
	}
	w1.destroy_body(victim_1).unwrap();
	w4.destroy_body(victim_4).unwrap();
	assert_worlds_bit_identical(&w1, &w4);

	#[cfg(feature = "serde")]
	let mid_snap = w1.save_snapshot();

	for _ in 0..60 {
		w1.step(DT);
		w4.step(DT);
	}
	assert_worlds_bit_identical(&w1, &w4);

	#[cfg(feature = "serde")]
	{
		let mut replay = world_with_threads(1);
		replay.load_snapshot(&mid_snap);
		for _ in 0..60 {
			replay.step(DT);
		}
		assert_worlds_bit_identical(&w1, &replay);
	}
}
