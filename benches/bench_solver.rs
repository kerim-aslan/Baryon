// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

//! Criterion micro-benchmark for contact velocity & NGS position solver scaling (~10/100/500 contacts).

#![forbid(unsafe_code)]
#![allow(missing_docs)]

use baryon::math::{Pose, Vec3};
use baryon::{BodyDesc, BodyType, PhysicsWorld, Shape, SimulationSettings};
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};

fn create_contact_pile_world(target_contacts: usize, position_iterations: usize, thread_count: usize) -> PhysicsWorld {
	// Each resting box on a flat floor produces ~4 contact points.
	let box_count = target_contacts.div_ceil(4).max(1);
	let mut settings = SimulationSettings {
		velocity_iterations: 8,
		position_iterations,
		thread_count,
		..Default::default()
	};
	settings.set_sleeping(false);

	let mut world = PhysicsWorld::new();
	world.set_settings(settings);
	world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));

	world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, -0.5, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::new(100.0, 0.5, 100.0),
			},
			body_type: BodyType::Static,
			..Default::default()
		})
		.expect("ground body");

	let cols = (box_count as f32).sqrt().ceil() as usize;
	for i in 0..box_count {
		let ix = i % cols;
		let iz = i / cols;
		let pos = Vec3::new((ix as f32) * 1.15, 0.51, (iz as f32) * 1.15);
		world
			.create_body(BodyDesc {
				pose: Pose::from_position(pos),
				shape: Shape::Box {
					half_extents: Vec3::splat(0.5),
				},
				mass: 1.0,
				..Default::default()
			})
			.expect("resting box");
	}

	// Settle boxes onto the ground plane so every step exercises full contact solving.
	for _ in 0..15 {
		world.step(1.0 / 60.0);
	}
	world
}

fn bench_solver(c: &mut Criterion) {
	let mut group = c.benchmark_group("solver_contacts");
	for contacts in [10_usize, 100, 500] {
		for (mode, pos_iters) in [("vel_only", 0_usize), ("vel_and_ngs", 4_usize)] {
			for threads in [1_usize, 4] {
				let id = format!("{mode}_{threads}T");
				group.bench_with_input(
					BenchmarkId::new(id, contacts),
					&(contacts, pos_iters, threads),
					|b, &(cnt, p_iters, t)| {
						let mut world = create_contact_pile_world(cnt, p_iters, t);
						b.iter(|| {
							world.step(1.0 / 60.0);
						});
					},
				);
			}
		}
	}
	group.finish();
}

criterion_group!(benches, bench_solver);
criterion_main!(benches);
