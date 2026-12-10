// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

//! Criterion micro-benchmark comparing 1T vs 4T across 32..=512 body scenes
//! for the lowered parallel thresholds (integrator, broadphase, and solver coloring).

#![forbid(unsafe_code)]
#![allow(missing_docs)]

use baryon::math::{Pose, Vec3};
use baryon::{BodyDesc, BodyType, PhysicsWorld, Shape, SimulationSettings};
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};

fn create_dense_grid_world(body_count: usize, thread_count: usize) -> PhysicsWorld {
	let mut settings = SimulationSettings {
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
				half_extents: Vec3::new(40.0, 0.5, 40.0),
			},
			body_type: BodyType::Static,
			..Default::default()
		})
		.expect("ground body");

	let side = 8_usize;
	for i in 0..body_count {
		let ix = i % side;
		let iz = (i / side) % side;
		let iy = i / (side * side);
		let pos = Vec3::new(
			(ix as f32 - 3.5) * 1.05,
			0.55 + (iy as f32) * 1.02,
			(iz as f32 - 3.5) * 1.05,
		);
		world
			.create_body(BodyDesc {
				pose: Pose::from_position(pos),
				shape: Shape::Box {
					half_extents: Vec3::splat(0.5),
				},
				mass: 1.0,
				..Default::default()
			})
			.expect("dynamic box");
	}

	// Settle contacts so broadphase, coloring, and solver are all active.
	for _ in 0..10 {
		world.step(1.0 / 60.0);
	}
	world
}

fn bench_parallel_thresholds(c: &mut Criterion) {
	let mut group = c.benchmark_group("parallel_thresholds_1t_vs_4t");
	for body_count in [32_usize, 64, 128, 256, 512] {
		for threads in [1_usize, 4] {
			let label = format!("{threads}T");
			group.bench_with_input(
				BenchmarkId::new(label, body_count),
				&(body_count, threads),
				|b, &(n, t)| {
					let mut world = create_dense_grid_world(n, t);
					b.iter(|| {
						world.step(1.0 / 60.0);
					});
				},
			);
		}
	}
	group.finish();
}

criterion_group!(benches, bench_parallel_thresholds);
criterion_main!(benches);
