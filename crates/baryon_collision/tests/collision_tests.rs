// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

//! Integration tests for `baryon_collision`.

use baryon_collision::{
	ACTIVE_EDGE_01, ACTIVE_EDGE_12, ACTIVE_EDGE_20, CompoundChild, ContactManifold, DynamicBvh, HeightfieldData,
	NarrowPhase, Shape, StaticMeshData, Triangle,
};
use baryon_core::BodyHandle;
use baryon_math::{Aabb, Pose, Quat, Ray, Vec3};
use core::f32::consts::FRAC_PI_4;
use std::sync::Arc;

#[test]
fn inertia_tensors_match_analytical_and_stay_continuous_at_small_scale() {
	let m = 2.0_f32;
	let r = 0.02_f32;
	let h = 0.04_f32;

	let sph = Shape::Sphere { radius: 0.01 };
	let i_sph = sph.compute_inertia_tensor(1.0);
	assert!((i_sph.x_axis.x - 4e-5).abs() < 1e-7);

	let cyl = Shape::Cylinder {
		radius: r,
		half_height: h * 0.5,
	};
	let i_cyl = cyl.compute_inertia_tensor(m);
	let expected_iy = 0.5 * m * r * r;
	let expected_ixz = (1.0 / 12.0) * m * (3.0 * r).mul_add(r, h * h);
	assert!((i_cyl.y_axis.y - expected_iy).abs() < 1e-7);
	assert!((i_cyl.x_axis.x - expected_ixz).abs() < 1e-7);
	assert!(i_cyl.x_axis.x < 1e-2, "must not jump to 1.0");

	let cone = Shape::Cone { radius: r, height: h };
	let i_cone = cone.compute_inertia_tensor(m);
	let expected_cone_iy = 0.3 * m * r * r;
	let expected_cone_ixz = (3.0 / 20.0) * m * (0.25 * h).mul_add(h, r * r);
	assert!((i_cone.y_axis.y - expected_cone_iy).abs() < 1e-7);
	assert!((i_cone.x_axis.x - expected_cone_ixz).abs() < 1e-7);

	let dumbbell = Shape::compound(vec![
		CompoundChild::new(
			Shape::Sphere { radius: 0.2 },
			Pose::from_position(Vec3::new(-1.0, 0.0, 0.0)),
		),
		CompoundChild::new(
			Shape::Sphere { radius: 0.2 },
			Pose::from_position(Vec3::new(1.0, 0.0, 0.0)),
		),
	]);
	let i_comp = dumbbell.compute_inertia_tensor(4.0);
	assert!((i_comp.y_axis.y - 4.064).abs() < 1e-4);
	assert!((i_comp.x_axis.x - 0.064).abs() < 1e-4);
}

#[test]
fn dynamic_bvh_matches_brute_force_aabb_and_ray_queries() {
	let mut bvh = DynamicBvh::new();
	let mut entries = Vec::new();
	for i in 0..200u32 {
		let x = ((i * 37) % 40) as f32 - 20.0;
		let y = ((i * 53) % 20) as f32 - 10.0;
		let z = ((i * 71) % 30) as f32 - 15.0;
		let aabb = Aabb::new(
			Vec3::new(x - 0.5, y - 0.5, z - 0.5),
			Vec3::new(x + 0.5, y + 0.5, z + 0.5),
		);
		let leaf = bvh.insert_leaf(i, &aabb);
		entries.push((i, leaf, aabb));
	}
	for (idx, (_, leaf, aabb)) in entries.iter_mut().enumerate() {
		if idx % 5 == 0 {
			bvh.remove_leaf(*leaf);
		} else if idx % 3 == 0 {
			let shifted = Aabb::new(aabb.min + Vec3::new(1.5, 0.0, 0.0), aabb.max + Vec3::new(1.5, 0.0, 0.0));
			*leaf = bvh.update_leaf_with_displacement(*leaf, &shifted, Vec3::new(1.5, 0.0, 0.0));
			*aabb = shifted;
		}
	}

	let q_aabb = Aabb::new(Vec3::new(-4.0, -3.0, -4.0), Vec3::new(4.0, 3.0, 4.0));
	let mut bvh_hits = Vec::new();
	bvh.query_aabb(&q_aabb, |id| bvh_hits.push(id));
	bvh_hits.sort_unstable();

	let mut brute_hits: Vec<u32> = entries
		.iter()
		.enumerate()
		.filter(|(idx, (_, _, aabb))| idx % 5 != 0 && aabb.intersects(&q_aabb))
		.map(|(_, (id, _, _))| *id)
		.collect();
	brute_hits.sort_unstable();
	assert_eq!(bvh_hits, brute_hits);

	let ray = Ray::try_new(Vec3::new(-30.0, 0.0, 0.0), Vec3::X, 60.0).unwrap();
	let mut bvh_ray = Vec::new();
	bvh.query_ray(&ray, |id| bvh_ray.push(id));
	bvh_ray.sort_unstable();
	let mut brute_ray: Vec<u32> = entries
		.iter()
		.enumerate()
		.filter(|(idx, (_, _, aabb))| idx % 5 != 0 && aabb.test_ray(&ray).is_some())
		.map(|(_, (id, _, _))| *id)
		.collect();
	brute_ray.sort_unstable();
	assert_eq!(bvh_ray, brute_ray);
}

#[test]
fn raycast_all_shapes_and_box_parallel_miss_regression() {
	let box_shape = Shape::Box {
		half_extents: Vec3::splat(1.0),
	};
	let parallel_miss = Ray::try_new(Vec3::new(-5.0, 1.0005, 0.0), Vec3::X, 20.0).unwrap();
	assert!(
		NarrowPhase::raycast(&box_shape, &Pose::IDENTITY, &parallel_miss).is_none(),
		"parallel ray outside box slab must miss cleanly"
	);

	let inside_ray = Ray::try_new(Vec3::ZERO, Vec3::X, 10.0).unwrap();
	let hit_sph = NarrowPhase::raycast(&Shape::Sphere { radius: 1.0 }, &Pose::IDENTITY, &inside_ray)
		.expect("inside sphere must hit at t=0");
	assert_eq!(hit_sph.distance, 0.0);
	assert!((hit_sph.normal - Vec3::NEG_X).length() < 1e-5);
	let hit_box = NarrowPhase::raycast(&box_shape, &Pose::IDENTITY, &inside_ray).expect("inside box must hit at t=0");
	assert_eq!(hit_box.distance, 0.0);
	assert!((hit_box.normal - Vec3::NEG_X).length() < 1e-5);

	let ray_down = Ray::try_new(Vec3::new(0.0, 5.0, 0.0), Vec3::NEG_Y, 10.0).unwrap();
	let h_cyl = NarrowPhase::raycast(
		&Shape::Cylinder {
			radius: 0.5,
			half_height: 1.0,
		},
		&Pose::IDENTITY,
		&ray_down,
	)
	.unwrap();
	assert!((h_cyl.distance - 4.0).abs() < 1e-4);

	let h_cap = NarrowPhase::raycast(
		&Shape::Capsule {
			radius: 0.5,
			height: 2.0,
		},
		&Pose::IDENTITY,
		&ray_down,
	)
	.unwrap();
	assert!((h_cap.distance - 3.5).abs() < 1e-4);

	let h_cone = NarrowPhase::raycast(
		&Shape::Cone {
			radius: 1.0,
			height: 2.0,
		},
		&Pose::from_position(Vec3::ZERO),
		&Ray::try_new(Vec3::new(0.0, -5.0, 0.0), Vec3::Y, 10.0).unwrap(),
	)
	.unwrap();
	assert!((h_cone.distance - 4.5).abs() < 1e-4);

	let oct = Shape::convex_hull(vec![Vec3::X, Vec3::NEG_X, Vec3::Y, Vec3::NEG_Y, Vec3::Z, Vec3::NEG_Z]);
	let h_hull = NarrowPhase::raycast(&oct, &Pose::IDENTITY, &ray_down).unwrap();
	assert!((h_hull.distance - 4.0).abs() < 2e-3);

	let graze_miss = Ray::try_new(Vec3::new(0.6, 5.0, 0.6), Vec3::NEG_Y, 10.0).unwrap();
	assert!(NarrowPhase::raycast(&oct, &Pose::IDENTITY, &graze_miss).is_none());

	let mesh = Arc::new(
		StaticMeshData::new(
			&[
				Vec3::new(-2.0, 0.0, -2.0),
				Vec3::new(2.0, 0.0, -2.0),
				Vec3::new(2.0, 0.0, 2.0),
				Vec3::new(-2.0, 0.0, 2.0),
			],
			&[0, 2, 1, 0, 3, 2],
		)
		.unwrap(),
	);
	let h_mesh = NarrowPhase::raycast(&Shape::StaticMesh(mesh), &Pose::IDENTITY, &ray_down).unwrap();
	assert!((h_mesh.distance - 5.0).abs() < 1e-4);

	let hf = Arc::new(HeightfieldData::new(3, 3, 1.0, vec![0.0; 9], true));
	let h_hf = NarrowPhase::raycast(&Shape::Heightfield(hf), &Pose::IDENTITY, &ray_down).unwrap();
	assert!((h_hf.distance - 5.0).abs() < 1e-4);
}

#[test]
fn surface_witness_invariant_and_epa_origin_on_face() {
	let box_a = Shape::Box {
		half_extents: Vec3::splat(0.5),
	};
	let half_b = Vec3::new(5.0, 0.5, 5.0);
	let pose_a = Pose::new(Vec3::new(0.0, 0.48, 0.0), Quat::from_rotation_y(0.3));
	let pose_b = Pose::from_position(Vec3::new(0.0, -0.5, 0.0));
	let mut m = ContactManifold::new(BodyHandle::default(), BodyHandle::default());
	assert!(NarrowPhase::test_box_box(
		Vec3::splat(0.5),
		&pose_a,
		half_b,
		&pose_b,
		&mut m,
	));
	assert_eq!(m.contact_count, 4);
	for cp in &m.contacts[..m.contact_count] {
		let wa = pose_a.transform_point(cp.local_point_a);
		let wb = pose_b.transform_point(cp.local_point_b);
		let sep = (wa - wb).dot(m.normal);
		assert!(
			(sep + cp.penetration).abs() < 1e-5,
			"surface witness invariant failed: sep={sep}, pen={}",
			cp.penetration
		);
		assert_ne!(cp.feature_id, 0);
	}

	let sph = Shape::Sphere { radius: 0.5 };
	let simplex = NarrowPhase::gjk(&box_a, &Pose::IDENTITY, &sph, &Pose::IDENTITY).unwrap();
	let epa_info = NarrowPhase::epa(&simplex, &box_a, &Pose::IDENTITY, &sph, &Pose::IDENTITY);
	assert!(epa_info.has_collision);
	assert!(epa_info.normal.is_normalized());
	assert!(epa_info.penetration >= 0.99 && epa_info.penetration <= 1.01);

	let hit = NarrowPhase::sweep_shape(
		&Shape::Sphere { radius: 0.5 },
		&Pose::from_position(Vec3::new(-5.0, 0.0, 0.0)),
		Vec3::X,
		10.0,
		&Shape::Box {
			half_extents: Vec3::splat(0.5),
		},
		&Pose::IDENTITY,
	)
	.expect("head-on sweep must hit");
	assert!((hit.distance - 4.0).abs() < 2e-3, "got {}", hit.distance);

	let diag = Vec3::new(1.0, 1.0, 0.0).normalize();
	let miss = NarrowPhase::sweep_shape(
		&Shape::Sphere { radius: 0.3 },
		&Pose::from_position(Vec3::new(0.0, 2.0, 0.0)),
		diag,
		10.0,
		&Shape::Box {
			half_extents: Vec3::splat(0.5),
		},
		&Pose::IDENTITY,
	);
	assert!(miss.is_none(), "diverging oblique sweep must miss cleanly");

	let hit_45 = NarrowPhase::sweep_shape(
		&Shape::Sphere { radius: 0.5 },
		&Pose::from_position(Vec3::new(-4.0, 0.0, 0.0)),
		Vec3::X,
		10.0,
		&Shape::Box {
			half_extents: Vec3::splat(0.5),
		},
		&Pose::new(Vec3::ZERO, Quat::from_rotation_y(FRAC_PI_4)),
	)
	.expect("rotated box sweep must hit");
	assert!((hit_45.distance - 2.7929).abs() < 3e-3, "got {}", hit_45.distance);
}

#[test]
fn mesh_and_heightfield_active_edge_filtering() {
	let verts = vec![
		Vec3::new(-2.0, 0.0, -2.0),
		Vec3::new(2.0, 0.0, -2.0),
		Vec3::new(2.0, 0.0, 2.0),
		Vec3::new(-2.0, 0.0, 2.0),
	];
	let mesh = StaticMeshData::new(&verts, &[0, 2, 1, 0, 3, 2]).unwrap();
	let mut found_diagonal_inactive = false;
	mesh.query_triangles_with_edges(&mesh.bounds(), |tri, mask| {
		if tri.v1 == verts[2] {
			assert_eq!(mask & ACTIVE_EDGE_01, 0, "flat diagonal must be inactive");
			assert_ne!(mask & ACTIVE_EDGE_12, 0);
			assert_ne!(mask & ACTIVE_EDGE_20, 0);
			found_diagonal_inactive = true;
		}
	});
	assert!(found_diagonal_inactive);

	let t0 = Triangle::new(verts[0], verts[2], verts[1]);
	let raw_tilted = Vec3::new(0.4, 0.9, -0.1).normalize();
	let filtered = NarrowPhase::filter_triangle_contact_normal(
		&t0,
		&Pose::IDENTITY,
		ACTIVE_EDGE_12 | ACTIVE_EDGE_20,
		Vec3::ZERO,
		raw_tilted,
	);
	assert!((filtered - Vec3::Y).length() < 1e-5);

	let cliff_verts = vec![
		Vec3::new(-1.0, 0.0, -1.0),
		Vec3::new(1.0, 0.0, -1.0),
		Vec3::new(1.0, 0.0, 1.0),
		Vec3::new(1.0, -2.0, -1.0),
		Vec3::new(1.0, -2.0, 1.0),
	];
	let cliff = StaticMeshData::new(&cliff_verts, &[0, 2, 1, 1, 2, 4]).unwrap();
	cliff.query_triangles_with_edges(&cliff.bounds(), |tri, mask| {
		if tri.v0 == cliff_verts[0] {
			assert_ne!(mask & ACTIVE_EDGE_12, 0, "90-deg convex cliff must be active");
		}
	});

	let hf = HeightfieldData::new(3, 3, 1.0, vec![0.0; 9], true);
	let mut checked = 0usize;
	hf.query_triangles_with_edges(&Aabb::new(Vec3::splat(-0.5), Vec3::splat(0.5)), |_, mask| {
		assert_ne!(mask, ACTIVE_EDGE_01 | ACTIVE_EDGE_12 | ACTIVE_EDGE_20);
		checked += 1;
	});
	assert!(checked > 0);
}

#[test]
fn raycast_inside_shapes_and_degenerate_capsule() {
	let ray_in = Ray::try_new(Vec3::ZERO, Vec3::X, 10.0).unwrap();
	for shape in [
		Shape::Capsule {
			radius: 0.5,
			height: 1.0,
		},
		Shape::Cylinder {
			radius: 0.5,
			half_height: 1.0,
		},
		Shape::Cone {
			radius: 0.5,
			height: 2.0,
		},
	] {
		let hit = NarrowPhase::raycast(&shape, &Pose::IDENTITY, &ray_in)
			.expect("ray starting inside primitive should hit at t=0");
		assert_eq!(hit.distance, 0.0);
		assert!(hit.normal.is_finite());
	}

	let ray_outside = Ray::try_new(Vec3::new(-3.0, 0.0, 0.0), Vec3::X, 10.0).unwrap();
	let degen_cap = Shape::Capsule {
		radius: 0.5,
		height: 0.0,
	};
	let hit = NarrowPhase::raycast(&degen_cap, &Pose::IDENTITY, &ray_outside)
		.expect("zero-height capsule should behave like sphere");
	assert!((hit.distance - 2.5).abs() < 1e-4);
}

#[test]
fn analytic_coaxial_capsule_and_piercing_capsule_box() {
	let rot_x = Pose::new(Vec3::ZERO, Quat::from_rotation_z(core::f32::consts::FRAC_PI_2));
	let coax =
		NarrowPhase::test_capsule_capsule(0.5, 1.0, &rot_x, 0.5, 1.0, &rot_x).expect("coaxial capsules must collide");
	assert!(coax.normal.is_finite());
	assert!((coax.normal.length() - 1.0).abs() < 1e-4);
	assert!(
		coax.normal.dot(Vec3::X).abs() < 1e-4,
		"normal must be orthogonal to capsule axis"
	);

	// Vertical capsule segment piercing straight through a flat box from y=-2 to y=+2.
	let pierce = NarrowPhase::test_capsule_box(0.5, 4.0, &Pose::IDENTITY, Vec3::new(1.0, 0.5, 1.0), &Pose::IDENTITY)
		.expect("piercing capsule must collide with box");
	assert!(
		pierce.penetration >= 0.9,
		"expected deep penetration, got {}",
		pierce.penetration
	);
}

#[test]
fn slice_box_axis_aligned_and_oblique_recursive() {
	use baryon_collision::{SliceGeometryLimits, slice_shape};
	use baryon_math::Plane;

	let box_shape = Shape::Box {
		half_extents: Vec3::ONE, // 2x2x2 => volume = 8.0
	};
	let limits = SliceGeometryLimits::default();

	// 1. Axis-aligned cut at x = 0.25 => positive width 0.75 (V=3.0), negative width 1.25 (V=5.0).
	let aa_plane = Plane::try_from_point_normal(Vec3::new(0.25, 0.0, 0.0), Vec3::X).unwrap();
	let aa = slice_shape(&box_shape, aa_plane, limits).expect("axis-aligned cut must succeed");
	assert!(matches!(aa.positive.shape, Shape::Box { .. }));
	assert!(matches!(aa.negative.shape, Shape::Box { .. }));
	assert!((aa.positive.volume - 3.0).abs() < 1e-4);
	assert!((aa.negative.volume - 5.0).abs() < 1e-4);
	assert!((aa.positive.local_offset - Vec3::new(0.625, 0.0, 0.0)).length() < 1e-4);
	assert!((aa.negative.local_offset - Vec3::new(-0.375, 0.0, 0.0)).length() < 1e-4);

	// 2. Oblique 45-degree cut => exact volume & CoM conservation + recursive re-slicing.
	let oblique = Plane::try_from_point_normal(Vec3::new(0.2, 0.1, 0.0), Vec3::new(1.0, 1.0, 0.0)).unwrap();
	let res = slice_shape(&box_shape, oblique, limits).expect("oblique cut must succeed");
	assert!(matches!(res.positive.shape, Shape::ConvexHull { .. }));
	assert!(matches!(res.negative.shape, Shape::ConvexHull { .. }));
	let total_v = res.positive.volume + res.negative.volume;
	assert!((total_v - 8.0).abs() < 1e-3, "expected total volume 8.0, got {total_v}");
	let combined_com =
		(res.positive.local_offset * res.positive.volume + res.negative.local_offset * res.negative.volume) / total_v;
	assert!(
		combined_com.length() < 1e-3,
		"CoM must be conserved, got {combined_com:?}"
	);
	assert!(!res.positive.mesh_indices.is_empty() && res.positive.mesh_indices.len().is_multiple_of(3));
	assert!(!res.negative.mesh_indices.is_empty() && res.negative.mesh_indices.len().is_multiple_of(3));

	// 3. Recursively slice both ConvexHull halves along Z = 0 => 4 pieces conserving total volume 8.0.
	let z_plane = Plane::try_from_point_normal(Vec3::ZERO, Vec3::Z).unwrap();
	let sub_pos = slice_shape(&res.positive.shape, z_plane, limits).expect("re-slicing positive hull must succeed");
	let sub_neg = slice_shape(&res.negative.shape, z_plane, limits).expect("re-slicing negative hull must succeed");
	let sum_4 = sub_pos.positive.volume + sub_pos.negative.volume + sub_neg.positive.volume + sub_neg.negative.volume;
	assert!((sum_4 - 8.0).abs() < 2e-3, "4-piece total volume mismatch: {sum_4}");
}

#[test]
fn slice_all_volumetric_primitives_compound_and_guards() {
	use baryon_collision::{SliceGeometryLimits, slice_shape};
	use baryon_math::Plane;

	let limits = SliceGeometryLimits::default();
	let plane = Plane::try_from_point_normal(Vec3::ZERO, Vec3::new(0.3, 1.0, 0.2)).unwrap();

	let shapes = [
		Shape::Sphere { radius: 0.8 },
		Shape::Capsule {
			radius: 0.4,
			height: 1.0,
		},
		Shape::Cylinder {
			radius: 0.5,
			half_height: 0.8,
		},
		Shape::Cone {
			radius: 0.6,
			height: 1.4,
		},
		Shape::compound(vec![
			CompoundChild::new(
				Shape::Box {
					half_extents: Vec3::splat(0.4),
				},
				Pose::from_position(Vec3::new(-0.5, 0.0, 0.0)),
			),
			CompoundChild::new(
				Shape::Sphere { radius: 0.4 },
				Pose::from_position(Vec3::new(0.5, 0.0, 0.0)),
			),
		]),
	];
	for s in &shapes {
		let cut = slice_shape(s, plane, limits).expect("volumetric shape must slice cleanly");
		assert!(cut.positive.volume > limits.min_volume);
		assert!(cut.negative.volume > limits.min_volume);
		assert!(cut.positive.shape.validate().is_ok());
		assert!(cut.negative.shape.validate().is_ok());
	}

	assert!(
		slice_shape(
			&Shape::Triangle(Triangle::new(Vec3::ZERO, Vec3::X, Vec3::Y)),
			plane,
			limits
		)
		.is_none()
	);
	let miss = Plane::try_from_point_normal(Vec3::new(10.0, 0.0, 0.0), Vec3::X).unwrap();
	assert!(
		slice_shape(
			&Shape::Box {
				half_extents: Vec3::ONE
			},
			miss,
			limits
		)
		.is_none()
	);
	let sliver = Plane::try_from_point_normal(Vec3::new(0.9999, 0.0, 0.0), Vec3::X).unwrap();
	assert!(
		slice_shape(
			&Shape::Box {
				half_extents: Vec3::ONE
			},
			sliver,
			limits
		)
		.is_none()
	);
}

#[test]
fn arc_shape_sharing_is_o1() {
	let hull_a = Shape::convex_hull(vec![Vec3::X, Vec3::NEG_X, Vec3::Y, Vec3::NEG_Y, Vec3::Z, Vec3::NEG_Z]);
	let hull_b = hull_a.clone();
	match (&hull_a, &hull_b) {
		(Shape::ConvexHull { vertices: va }, Shape::ConvexHull { vertices: vb }) => {
			assert!(Arc::ptr_eq(va, vb));
		}
		_ => panic!("expected ConvexHull"),
	}

	let comp_a = Shape::compound(vec![CompoundChild::new(Shape::Sphere { radius: 0.5 }, Pose::IDENTITY)]);
	let comp_b = comp_a.clone();
	match (&comp_a, &comp_b) {
		(Shape::Compound(ca), Shape::Compound(cb)) => {
			assert!(Arc::ptr_eq(ca, cb));
		}
		_ => panic!("expected Compound"),
	}
}

#[cfg(feature = "serde")]
#[test]
fn serde_roundtrip() {
	use baryon_collision::{RaycastHit, SweepHit};
	use slotmap::SlotMap;

	let mut handles: SlotMap<BodyHandle, u8> = SlotMap::with_key();
	let a = handles.insert(1);
	let b = handles.insert(2);

	let hull = Shape::convex_hull(vec![Vec3::X, Vec3::NEG_X, Vec3::Y, Vec3::Z]);
	let comp = Shape::compound(vec![CompoundChild::new(hull.clone(), Pose::IDENTITY)]);
	let mesh = Shape::StaticMesh(Arc::new(
		StaticMeshData::new(&[Vec3::ZERO, Vec3::X, Vec3::Z], &[0, 1, 2]).unwrap(),
	));
	let hf = Shape::Heightfield(Arc::new(HeightfieldData::new(2, 2, 1.0, vec![0.0; 4], false)));

	for shape in [hull, comp, mesh, hf] {
		let json = serde_json::to_string(&shape).unwrap();
		assert_eq!(serde_json::from_str::<Shape>(&json).unwrap(), shape);
	}

	let mut bvh = DynamicBvh::new();
	let _ = bvh.insert_leaf(42_u32, &Aabb::new(Vec3::ZERO, Vec3::ONE));
	let j_bvh = serde_json::to_string(&bvh).unwrap();
	assert_eq!(serde_json::from_str::<DynamicBvh<u32>>(&j_bvh).unwrap(), bvh);

	let mut manifold = ContactManifold::new(a, b);
	manifold.normal = Vec3::Y;
	manifold.compute_tangents();
	let j_m = serde_json::to_string(&manifold).unwrap();
	assert_eq!(serde_json::from_str::<ContactManifold>(&j_m).unwrap(), manifold);

	let ray_hit = RaycastHit {
		position: Vec3::ONE,
		normal: Vec3::Y,
		distance: 1.0,
		body: Some(a),
	};
	let sweep_hit = SweepHit {
		point: Vec3::ONE,
		normal: Vec3::Y,
		distance: 1.0,
		fraction: 0.5,
		body: Some(b),
	};
	assert_eq!(
		serde_json::from_str::<RaycastHit>(&serde_json::to_string(&ray_hit).unwrap()).unwrap(),
		ray_hit
	);
	assert_eq!(
		serde_json::from_str::<SweepHit>(&serde_json::to_string(&sweep_hit).unwrap()).unwrap(),
		sweep_hit
	);
}

#[test]
fn terrain_overlap_and_sweep_as_first_shape_are_guarded() {
	let mesh = Shape::StaticMesh(Arc::new(
		StaticMeshData::new(
			&[
				Vec3::new(-1.0, 0.0, -1.0),
				Vec3::new(1.0, 0.0, -1.0),
				Vec3::new(0.0, 0.0, 1.0),
			],
			&[0, 1, 2],
		)
		.unwrap(),
	));
	let hf = Shape::Heightfield(Arc::new(HeightfieldData::new(2, 2, 2.0, vec![0.0; 4], true)));
	let sphere = Shape::Sphere { radius: 0.4 };

	assert!(!NarrowPhase::test_overlap(
		&mesh,
		&Pose::IDENTITY,
		&mesh,
		&Pose::IDENTITY
	));
	assert!(!NarrowPhase::test_overlap(&mesh, &Pose::IDENTITY, &hf, &Pose::IDENTITY));
	assert!(!NarrowPhase::test_overlap(&hf, &Pose::IDENTITY, &mesh, &Pose::IDENTITY));
	assert!(NarrowPhase::sweep_shape(&mesh, &Pose::IDENTITY, Vec3::Y, 2.0, &sphere, &Pose::IDENTITY).is_none());
	assert!(NarrowPhase::sweep_shape(&hf, &Pose::IDENTITY, Vec3::Y, 2.0, &sphere, &Pose::IDENTITY).is_none());
}
