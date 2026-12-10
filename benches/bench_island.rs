// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

//! Criterion micro-benchmark for multi-island build & parallel island preparation (100/500/2000 bodies).

#![forbid(unsafe_code)]
#![allow(missing_docs)]

use baryon::math::{Pose, Vec3};
use baryon::{BodyDesc, BodyType, PhysicsWorld, Shape, SimulationSettings};
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};

fn create_multi_island_world(body_count: usize, thread_count: usize) -> PhysicsWorld {
	let mut settings = SimulationSettings {
		velocity_iterations: 1,
		position_iterations: 0,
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
				half_extents: Vec3::new(500.0, 0.5, 500.0),
			},
			body_type: BodyType::Static,
			..Default::default()
		})
		.expect("ground body");

	// Arrange bodies into 4-box stacks spaced 5 m apart -> body_count / 4 distinct active islands.
	let stack_size = 4usize;
	let num_stacks = body_count.div_ceil(stack_size);
	let cols = (num_stacks as f32).sqrt().ceil() as usize;

	for i in 0..body_count {
		let stack_idx = i / stack_size;
		let level = i % stack_size;
		let gx = stack_idx % cols;
		let gz = stack_idx / cols;
		let pos = Vec3::new((gx as f32) * 5.0, 0.5 + (level as f32) * 1.01, (gz as f32) * 5.0);
		world
			.create_body(BodyDesc {
				pose: Pose::from_position(pos),
				shape: Shape::Box {
					half_extents: Vec3::splat(0.5),
				},
				mass: 1.0,
				..Default::default()
			})
			.expect("stack box");
	}

	for _ in 0..10 {
		world.step(1.0 / 60.0);
	}
	world
}

fn bench_island(c: &mut Criterion) {
	let mut group = c.benchmark_group("island_build_and_prep");
	for count in [100_usize, 500, 2000] {
		for threads in [1_usize, 4] {
			let label = format!("{threads}T");
			group.bench_with_input(BenchmarkId::new(label, count), &(count, threads), |b, &(n, t)| {
				let mut world = create_multi_island_world(n, t);
				b.iter(|| {
					world.step(1.0 / 60.0);
				});
			});
		}
	}
	group.finish();
}

criterion_group!(benches, bench_island);
criterion_main!(benches);
