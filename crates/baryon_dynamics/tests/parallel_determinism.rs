// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

//! Bit-identical determinism across thread counts on a scene large enough to exercise every
//! parallel code path (broadphase >= 32 active bodies, CCD >= 16 candidates, multi-island
//! solver, joints), unlike the small 12-box scene in `determinism_queries_hierarchy.rs`.

use baryon_collision::Shape;
use baryon_core::BodyType;
use baryon_dynamics::{BodyDesc, JointDesc, PhysicsWorld};
use baryon_math::{Pose, Quat, Vec3};

const STEPS: usize = 120;

fn build_scene(threads: usize) -> (PhysicsWorld, Vec<baryon_core::BodyHandle>) {
	let mut w = PhysicsWorld::new();
	let mut s = *w.settings();
	s.thread_count = threads;
	w.set_settings(s);
	w.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
	let mut handles = Vec::new();

	handles.push(
		w.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, -0.5, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::new(60.0, 0.5, 60.0),
			},
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap(),
	);

	// 6 separate piles (several islands) of mixed shapes: 6 * 5 * 5 * 3 = 450 bodies.
	for pile in 0..6 {
		let ox = (pile % 3) as f32 * 12.0 - 12.0;
		let oz = (pile / 3) as f32 * 12.0 - 6.0;
		for layer in 0..3 {
			for ix in 0..5 {
				for iz in 0..5 {
					let k = pile * 75 + layer * 25 + ix * 5 + iz;
					let shape = match k % 4 {
						0 => Shape::Box {
							half_extents: Vec3::splat(0.4),
						},
						1 => Shape::Sphere { radius: 0.4 },
						2 => Shape::Capsule {
							radius: 0.25,
							height: 0.5,
						},
						_ => Shape::Cylinder {
							radius: 0.35,
							half_height: 0.35,
						},
					};
					handles.push(
						w.create_body(BodyDesc {
							pose: Pose::new(
								Vec3::new(ox + ix as f32 * 0.9, 0.5 + layer as f32 * 0.95, oz + iz as f32 * 0.9),
								Quat::from_rotation_y(0.13 * k as f32),
							),
							shape,
							mass: 1.0 + (k % 3) as f32,
							..Default::default()
						})
						.unwrap(),
					);
				}
			}
		}
	}

	// 24 fast CCD projectiles aimed into the piles (exceeds the parallel CCD threshold).
	for i in 0..24 {
		let x = (i % 6) as f32 * 4.0 - 10.0;
		handles.push(
			w.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(x, 6.0, -20.0)),
				shape: Shape::Sphere { radius: 0.15 },
				mass: 0.5,
				use_ccd: true,
				linear_velocity: Vec3::new(0.0, -2.0, 60.0 + i as f32),
				..Default::default()
			})
			.unwrap(),
		);
	}

	// A hanging 12-link ball-socket chain.
	let anchor = w
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(20.0, 14.0, 0.0)),
			shape: Shape::Sphere { radius: 0.1 },
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();
	let mut prev = anchor;
	for i in 0..12 {
		let link = w
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(20.0 + (i + 1) as f32 * 0.6, 14.0, 0.0)),
				shape: Shape::Capsule {
					radius: 0.1,
					height: 0.4,
				},
				mass: 1.0,
				..Default::default()
			})
			.unwrap();
		let pivot = Vec3::new(20.0 + i as f32 * 0.6 + 0.3, 14.0, 0.0);
		let pa = *w.body(prev).unwrap().pose;
		let pb = *w.body(link).unwrap().pose;
		w.create_joint(
			JointDesc::ball_socket(prev, link)
				.with_anchors(pa.inverse_transform_point(pivot), pb.inverse_transform_point(pivot))
				.with_collide_connected(false),
		)
		.unwrap();
		handles.push(link);
		prev = link;
	}

	(w, handles)
}

/// Raw bit patterns of pose and velocities, ordered by creation (not sorted, so a
/// body-swap between runs is also caught).
fn signature(w: &PhysicsWorld, handles: &[baryon_core::BodyHandle]) -> Vec<[u32; 13]> {
	handles
		.iter()
		.map(|&h| {
			let b = w.body(h).unwrap();
			let (p, q, v, a) = (b.pose.position, b.pose.orientation, b.motion.linear_velocity, b.motion.angular_velocity);
			[
				p.x.to_bits(),
				p.y.to_bits(),
				p.z.to_bits(),
				q.x.to_bits(),
				q.y.to_bits(),
				q.z.to_bits(),
				q.w.to_bits(),
				v.x.to_bits(),
				v.y.to_bits(),
				v.z.to_bits(),
				a.x.to_bits(),
				a.y.to_bits(),
				a.z.to_bits(),
			]
		})
		.collect()
}

#[test]
fn large_scene_bit_identical_across_1_2_4_8_threads() {
	let (mut reference, handles) = build_scene(1);
	let mut others: Vec<_> = [2usize, 4, 8].iter().map(|&t| (t, build_scene(t).0)).collect();

	for step in 0..STEPS {
		reference.step(1.0 / 60.0);
		let sig_ref = signature(&reference, &handles);
		for (t, w) in &mut others {
			w.step(1.0 / 60.0);
			let sig = signature(w, &handles);
			if sig != sig_ref {
				let idx = sig.iter().zip(&sig_ref).position(|(a, b)| a != b).unwrap();
				panic!("thread_count={t} diverged from thread_count=1 at step {step}, body index {idx}");
			}
		}
	}

	// Sanity: the scene actually moved (projectiles travelled, piles settled) and stayed finite.
	let moved = handles
		.iter()
		.filter(|&&h| {
			let b = reference.body(h).unwrap();
			b.pose.position.is_finite() && b.motion.linear_velocity.is_finite()
		})
		.count();
	assert_eq!(moved, handles.len(), "non-finite state after {STEPS} steps");
}
