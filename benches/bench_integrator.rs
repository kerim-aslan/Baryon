// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

//! Criterion micro-benchmark for SoA velocity + position integration (100/1000/5000 bodies).

#![forbid(unsafe_code)]
#![allow(missing_docs)]

use baryon::math::{Pose, Vec3};
use baryon::{BodyDesc, PhysicsWorld, Shape, SimulationSettings};
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};

fn create_free_flight_world(body_count: usize, thread_count: usize) -> PhysicsWorld {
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

	let side = (body_count as f32).cbrt().ceil() as usize;
	for i in 0..body_count {
		let ix = i % side;
		let iy = (i / side) % side;
		let iz = i / (side * side);
		// Widely spaced so broadphase produces zero overlapping pairs and isolates integration.
		let pos = Vec3::new((ix as f32) * 10.0, (iy as f32) * 10.0, (iz as f32) * 10.0);
		world
			.create_body(BodyDesc {
				pose: Pose::from_position(pos),
				shape: Shape::Sphere { radius: 0.5 },
				mass: 1.0,
				linear_velocity: Vec3::new(0.2, 0.0, -0.1),
				angular_velocity: Vec3::new(0.1, 0.2, 0.0),
				..Default::default()
			})
			.expect("free-flight sphere");
	}
	world
}

fn bench_integrator(c: &mut Criterion) {
	let mut group = c.benchmark_group("integrator_soa");
	for count in [100_usize, 1000, 5000] {
		for threads in [1_usize, 4] {
			let label = format!("{threads}T");
			group.bench_with_input(BenchmarkId::new(label, count), &(count, threads), |b, &(n, t)| {
				let mut world = create_free_flight_world(n, t);
				b.iter(|| {
					world.step(1.0 / 60.0);
				});
			});
		}
	}
	group.finish();
}

criterion_group!(benches, bench_integrator);
criterion_main!(benches);
