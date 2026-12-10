// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

//! Criterion micro-benchmark for `DynamicBvh` update and scalar vs 4-wide AABB traversal.

#![forbid(unsafe_code)]
#![allow(missing_docs)]

use baryon::collision::DynamicBvh;
use baryon::math::{Aabb, Vec3};
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use std::hint::black_box;

fn build_grid_bvh(count: usize) -> (DynamicBvh<u32>, Vec<u32>, Vec<Aabb>) {
	let mut bvh = DynamicBvh::new();
	let mut nodes = Vec::with_capacity(count);
	let mut queries = Vec::with_capacity(count);
	let side = (count as f32).cbrt().ceil() as usize;

	for i in 0..count {
		let ix = i % side;
		let iy = (i / side) % side;
		let iz = i / (side * side);
		let center = Vec3::new((ix as f32) * 1.8, (iy as f32) * 1.8, (iz as f32) * 1.8);
		let aabb = Aabb::from_center_half_extents(center, Vec3::splat(0.75));
		nodes.push(bvh.insert_leaf(i as u32, &aabb));
		queries.push(Aabb::from_center_half_extents(center, Vec3::splat(1.2)));
	}

	(bvh, nodes, queries)
}

fn bench_broadphase(c: &mut Criterion) {
	let mut group = c.benchmark_group("broadphase_bvh");

	for count in [100_usize, 500, 2000] {
		group.bench_with_input(BenchmarkId::new("query_aabb_scalar", count), &count, |b, &n| {
			let (bvh, _, queries) = build_grid_bvh(n);
			b.iter(|| {
				let mut hits = 0usize;
				for q in &queries {
					bvh.query_aabb(q, |id| {
						hits = hits.wrapping_add(id as usize);
					});
				}
				black_box(hits)
			});
		});

		group.bench_with_input(BenchmarkId::new("query_aabb_4wide", count), &count, |b, &n| {
			let (bvh, _, queries) = build_grid_bvh(n);
			b.iter(|| {
				let mut hits = 0usize;
				for q in &queries {
					bvh.query_aabb_4wide(q, |id| {
						hits = hits.wrapping_add(id as usize);
					});
				}
				black_box(hits)
			});
		});

		group.bench_with_input(BenchmarkId::new("update_leaf_displacement", count), &count, |b, &n| {
			let (mut bvh, mut nodes, _) = build_grid_bvh(n);
			let side = (n as f32).cbrt().ceil() as usize;
			let mut step = 0u32;
			b.iter(|| {
				step = step.wrapping_add(1);
				let sign = if step.is_multiple_of(2) { 1.0_f32 } else { -1.0_f32 };
				let disp = Vec3::new(0.25 * sign, 0.0, 0.0);
				for (i, node) in nodes.iter_mut().enumerate() {
					let ix = i % side;
					let iy = (i / side) % side;
					let iz = i / (side * side);
					let center = Vec3::new((ix as f32) * 1.8 + 0.25 * sign, (iy as f32) * 1.8, (iz as f32) * 1.8);
					let aabb = Aabb::from_center_half_extents(center, Vec3::splat(0.75));
					*node = bvh.update_leaf_with_displacement(*node, &aabb, disp);
				}
				black_box(nodes[0])
			});
		});
	}

	group.finish();
}

criterion_group!(benches, bench_broadphase);
criterion_main!(benches);
