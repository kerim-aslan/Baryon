// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

//! Criterion micro-benchmark for isolated narrowphase shape-pair queries (analytic + GJK/EPA + mesh).

#![forbid(unsafe_code)]
#![allow(missing_docs)]

use baryon::BodyHandle;
use baryon::collision::{ContactManifold, NarrowPhase, Shape, StaticMeshData};
use baryon::math::{Aabb, Pose, Quat, Vec3};
use criterion::{Criterion, criterion_group, criterion_main};
use std::hint::black_box;
use std::sync::Arc;

fn icosahedron_vertices(radius: f32) -> Vec<Vec3> {
	let phi = (1.0 + 5.0_f32.sqrt()) * 0.5;
	let raw = [
		Vec3::new(-1.0, phi, 0.0),
		Vec3::new(1.0, phi, 0.0),
		Vec3::new(-1.0, -phi, 0.0),
		Vec3::new(1.0, -phi, 0.0),
		Vec3::new(0.0, -1.0, phi),
		Vec3::new(0.0, 1.0, phi),
		Vec3::new(0.0, -1.0, -phi),
		Vec3::new(0.0, 1.0, -phi),
		Vec3::new(phi, 0.0, -1.0),
		Vec3::new(phi, 0.0, 1.0),
		Vec3::new(-phi, 0.0, -1.0),
		Vec3::new(-phi, 0.0, 1.0),
	];
	raw.into_iter().map(|v| v.normalize() * radius).collect()
}

fn terrain_mesh_patch() -> StaticMeshData {
	let mut vertices = Vec::new();
	let mut indices = Vec::new();
	let grid = 8_usize;
	for iz in 0..=grid {
		for ix in 0..=grid {
			let x = (ix as f32) - 4.0;
			let z = (iz as f32) - 4.0;
			let y = 0.15 * (x * 0.7).sin() * (z * 0.7).cos();
			vertices.push(Vec3::new(x, y, z));
		}
	}
	let stride = (grid + 1) as u32;
	for iz in 0..(grid as u32) {
		for ix in 0..(grid as u32) {
			let i0 = iz * stride + ix;
			let i1 = i0 + 1;
			let i2 = i0 + stride;
			let i3 = i2 + 1;
			indices.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
		}
	}
	StaticMeshData::new(&vertices, &indices).expect("terrain mesh")
}

fn bench_gjk_epa(c: &mut Criterion) {
	let mut group = c.benchmark_group("narrowphase_pairs");

	let pose_a = Pose::new(Vec3::new(0.0, 0.85, 0.0), Quat::from_rotation_y(0.35));
	let pose_b = Pose::new(Vec3::ZERO, Quat::from_rotation_x(0.2));

	group.bench_function("box_sphere", |b| {
		b.iter(|| {
			black_box(NarrowPhase::test_sphere_box(
				black_box(0.5),
				black_box(&pose_a),
				black_box(Vec3::splat(0.5)),
				black_box(&pose_b),
			))
		});
	});

	group.bench_function("box_box", |b| {
		let mut manifold = ContactManifold::new(BodyHandle::default(), BodyHandle::default());
		b.iter(|| {
			manifold.contact_count = 0;
			black_box(NarrowPhase::test_box_box(
				black_box(Vec3::splat(0.5)),
				black_box(&pose_a),
				black_box(Vec3::splat(0.5)),
				black_box(&pose_b),
				&mut manifold,
			))
		});
	});

	group.bench_function("capsule_box", |b| {
		b.iter(|| {
			black_box(NarrowPhase::test_capsule_box(
				black_box(0.35),
				black_box(0.8),
				black_box(&pose_a),
				black_box(Vec3::splat(0.5)),
				black_box(&pose_b),
			))
		});
	});

	let hull_a = Shape::convex_hull(icosahedron_vertices(0.6));
	let hull_b = Shape::convex_hull(icosahedron_vertices(0.6));
	group.bench_function("hull_hull_gjk_epa", |b| {
		b.iter(|| {
			let hit = NarrowPhase::gjk(
				black_box(&hull_a),
				black_box(&pose_a),
				black_box(&hull_b),
				black_box(&pose_b),
			)
			.map(|simplex| NarrowPhase::epa(&simplex, &hull_a, &pose_a, &hull_b, &pose_b));
			black_box(hit)
		});
	});

	let mesh: Arc<StaticMeshData> = Arc::new(terrain_mesh_patch());
	let hull_on_mesh_pose = Pose::new(Vec3::new(0.2, 0.35, -0.1), Quat::from_rotation_z(0.25));
	let mesh_pose = Pose::IDENTITY;
	let query_aabb = Aabb::from_center_half_extents(hull_on_mesh_pose.position, Vec3::splat(0.75));
	group.bench_function("hull_mesh_gjk_epa", |b| {
		b.iter(|| {
			let mut count = 0usize;
			mesh.query_triangles(&query_aabb, |tri| {
				let tri_shape = Shape::Triangle(*tri);
				if let Some(simplex) = NarrowPhase::gjk(&hull_a, &hull_on_mesh_pose, &tri_shape, &mesh_pose) {
					let info = NarrowPhase::epa(&simplex, &hull_a, &hull_on_mesh_pose, &tri_shape, &mesh_pose);
					black_box(info);
					count += 1;
				}
			});
			black_box(count)
		});
	});

	group.finish();
}

criterion_group!(benches, bench_gjk_epa);
criterion_main!(benches);
