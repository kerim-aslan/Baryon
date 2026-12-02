// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

//! Unit and integration tests for Voronoi and multi-plane polyhedron fracture in `baryon_collision`.

use baryon_collision::{
	CompoundChild, Shape, SliceGeometryLimits, StaticMeshData, Triangle, VoronoiPattern, fracture_shape,
	generate_voronoi_sites, slice_shape, slice_shape_planes,
};
use baryon_math::{Plane, Pose, Vec3};

fn expected_poly_volume(shape: &Shape) -> f32 {
	match shape {
		Shape::Box { half_extents } => 8.0 * half_extents.x * half_extents.y * half_extents.z,
		Shape::Compound(children) => children.iter().map(|c| expected_poly_volume(&c.shape)).sum(),
		Shape::ConvexHull { .. } => {
			let res = slice_shape(
				shape,
				Plane::try_from_point_normal(Vec3::ZERO, Vec3::Y).unwrap(),
				SliceGeometryLimits::default(),
			)
			.unwrap();
			res.positive.volume + res.negative.volume
		}
		_ => shape.volume_estimate(),
	}
}

#[test]
fn voronoi_fracture_conserves_volume_across_shape_types() {
	let limits = SliceGeometryLimits::default();
	let shapes = [
		Shape::Box {
			half_extents: Vec3::new(1.0, 0.8, 0.6),
		},
		Shape::Sphere { radius: 0.9 },
		Shape::Cylinder {
			radius: 0.6,
			half_height: 0.9,
		},
		Shape::Cone {
			radius: 0.7,
			height: 1.5,
		},
		Shape::Capsule {
			radius: 0.45,
			height: 1.0,
		},
		Shape::convex_hull(vec![
			Vec3::new(-0.8, -0.5, -0.6),
			Vec3::new(0.9, -0.5, -0.4),
			Vec3::new(0.5, -0.5, 0.8),
			Vec3::new(-0.6, -0.5, 0.7),
			Vec3::new(0.0, 1.1, 0.0),
			Vec3::new(0.4, 0.8, 0.3),
		]),
		Shape::compound(vec![
			CompoundChild::new(
				Shape::Box {
					half_extents: Vec3::new(0.4, 0.4, 0.4),
				},
				Pose::from_position(Vec3::new(-0.6, 0.0, 0.0)),
			),
			CompoundChild::new(
				Shape::Box {
					half_extents: Vec3::new(0.4, 0.4, 0.4),
				},
				Pose::from_position(Vec3::new(0.6, 0.0, 0.0)),
			),
		]),
	];

	let pattern = VoronoiPattern::Uniform {
		cell_count: 10,
		seed: 42,
	};

	for (idx, shape) in shapes.iter().enumerate() {
		let pieces = fracture_shape(shape, &pattern, limits);
		assert!(
			pieces.len() >= 6,
			"shape {idx} produced too few pieces: {}",
			pieces.len()
		);
		let total_vol: f32 = pieces.iter().map(|p| p.volume).sum();
		let expected = expected_poly_volume(shape);
		// Polyhedral approximation of curved shapes (sphere/cylinder/cone/capsule) is slightly inscribed.
		let rel_err = (total_vol - expected).abs() / expected;
		let tol = match shape {
			Shape::Box { .. } | Shape::Compound(_) => 1e-4,
			Shape::ConvexHull { .. } => 1e-2,
			_ => 0.15,
		};
		assert!(
			rel_err <= tol,
			"shape {idx} volume mismatch: got {total_vol}, expected {expected} (rel_err={rel_err})"
		);
		for p in &pieces {
			assert!(p.shape.validate().is_ok());
			assert!(p.volume >= limits.min_volume);
			assert!(p.mesh_indices.len() >= 12);
		}
	}
}

#[test]
fn impact_clustered_produces_smaller_shards_near_impact() {
	let shape = Shape::Box {
		half_extents: Vec3::new(2.0, 1.0, 1.0),
	};
	let impact = Vec3::new(1.8, 0.0, 0.0);
	let pattern = VoronoiPattern::ImpactClustered {
		impact_point: impact,
		cell_count: 16,
		concentration: 3.0,
		seed: 1337,
	};

	let pieces = fracture_shape(&shape, &pattern, SliceGeometryLimits::default());
	assert!(pieces.len() >= 10, "expected >= 10 shards, got {}", pieces.len());

	let mut near_vols = Vec::new();
	let mut far_vols = Vec::new();
	for p in &pieces {
		if (p.local_offset - impact).length() < 1.2 {
			near_vols.push(p.volume);
		} else {
			far_vols.push(p.volume);
		}
	}
	assert!(!near_vols.is_empty() && !far_vols.is_empty());
	let avg_near: f32 = near_vols.iter().sum::<f32>() / (near_vols.len() as f32);
	let avg_far: f32 = far_vols.iter().sum::<f32>() / (far_vols.len() as f32);
	assert!(
		avg_near < avg_far,
		"expected smaller average shard volume near impact: near={avg_near}, far={avg_far}"
	);
}

#[test]
fn slice_shape_planes_splits_box_into_eight_octants() {
	let shape = Shape::Box {
		half_extents: Vec3::splat(1.0),
	};
	let planes = [
		Plane::try_from_point_normal(Vec3::ZERO, Vec3::X).unwrap(),
		Plane::try_from_point_normal(Vec3::ZERO, Vec3::Y).unwrap(),
		Plane::try_from_point_normal(Vec3::ZERO, Vec3::Z).unwrap(),
	];

	let pieces = slice_shape_planes(&shape, &planes, SliceGeometryLimits::default());
	assert_eq!(pieces.len(), 8);
	for p in &pieces {
		assert!((p.volume - 1.0).abs() < 1e-4, "octant volume={}", p.volume);
		assert!((p.local_offset.x.abs() - 0.5).abs() < 1e-4);
		assert!((p.local_offset.y.abs() - 0.5).abs() < 1e-4);
		assert!((p.local_offset.z.abs() - 0.5).abs() < 1e-4);
	}
}

#[test]
fn non_volumetric_shapes_return_empty_and_sites_are_deterministic() {
	let tri = Shape::Triangle(Triangle::new(Vec3::ZERO, Vec3::X, Vec3::Z));
	let mesh = Shape::StaticMesh(std::sync::Arc::new(
		StaticMeshData::new(&[Vec3::ZERO, Vec3::X, Vec3::Z], &[0, 1, 2]).unwrap(),
	));
	let pattern = VoronoiPattern::Uniform {
		cell_count: 6,
		seed: 99,
	};

	assert!(fracture_shape(&tri, &pattern, SliceGeometryLimits::default()).is_empty());
	assert!(fracture_shape(&mesh, &pattern, SliceGeometryLimits::default()).is_empty());
	assert!(generate_voronoi_sites(&tri, &pattern).is_empty());

	let box_shape = Shape::Box {
		half_extents: Vec3::splat(1.0),
	};
	let a = fracture_shape(&box_shape, &pattern, SliceGeometryLimits::default());
	let b = fracture_shape(&box_shape, &pattern, SliceGeometryLimits::default());
	assert_eq!(a, b);
}
