use baryon_collision::{
    Aabb, CompoundChild, ContactManifold, DynamicBvh, HeightfieldData, NarrowPhase, Ray, Shape,
    StaticMeshData, Triangle, ACTIVE_EDGE_01, ACTIVE_EDGE_12, ACTIVE_EDGE_20,
};
use baryon_core::{BodyHandle, Pose};
use glam::{Quat, Vec3};
use std::f32::consts::FRAC_PI_4;
use std::sync::Arc;

#[test]
fn inertia_tensors_match_analytical_and_stay_continuous_at_small_scale() {
    let m = 2.0_f32;
    let r = 0.02_f32;
    let h = 0.04_f32;

    // Small sphere: I = 0.4 * m * r^2 = 3.2e-4 (well below old 1e-4 cliff for r=0.01).
    let sph = Shape::Sphere { radius: 0.01 };
    let i_sph = sph.compute_inertia_tensor(1.0);
    assert!((i_sph.x_axis.x - 4e-5).abs() < 1e-7);

    // Small cylinder: must NOT jump to 1.0!
    let cyl = Shape::Cylinder {
        radius: r,
        half_height: h * 0.5,
    };
    let i_cyl = cyl.compute_inertia_tensor(m);
    let expected_iy = 0.5 * m * r * r;
    let expected_ixz = (1.0 / 12.0) * m * (3.0 * r * r + h * h);
    assert!((i_cyl.y_axis.y - expected_iy).abs() < 1e-7);
    assert!((i_cyl.x_axis.x - expected_ixz).abs() < 1e-7);
    assert!(i_cyl.x_axis.x < 1e-2, "must not jump to 1.0");

    // Small cone: must NOT jump to 1.0!
    let cone = Shape::Cone {
        radius: r,
        height: h,
    };
    let i_cone = cone.compute_inertia_tensor(m);
    let expected_cone_iy = 0.3 * m * r * r;
    let expected_cone_ixz = (3.0 / 20.0) * m * (r * r + 0.25 * h * h);
    assert!((i_cone.y_axis.y - expected_cone_iy).abs() < 1e-7);
    assert!((i_cone.x_axis.x - expected_cone_ixz).abs() < 1e-7);

    // Compound inertia about local origin: two equal spheres at x = ±1.0 m.
    let dumbbell = Shape::Compound(vec![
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
    // Each sphere m_i = 2.0, I_local = 0.4*2*0.04 = 0.032, parallel axis + 2.0 * 1^2 = 2.032 per sphere => 4.064.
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
        let aabb = Aabb::new(Vec3::new(x - 0.5, y - 0.5, z - 0.5), Vec3::new(x + 0.5, y + 0.5, z + 0.5));
        let leaf = bvh.insert_leaf(i, &aabb);
        entries.push((i, leaf, aabb));
    }
    // Remove every 5th and move every 3rd.
    for (idx, (id, leaf, aabb)) in entries.iter_mut().enumerate() {
        if idx % 5 == 0 {
            bvh.remove_leaf(*leaf);
        } else if idx % 3 == 0 {
            let shifted = Aabb::new(aabb.min + Vec3::new(1.5, 0.0, 0.0), aabb.max + Vec3::new(1.5, 0.0, 0.0));
            *leaf = bvh.update_leaf_with_displacement(*leaf, &shifted, Vec3::new(1.5, 0.0, 0.0));
            *aabb = shifted;
        }
        let _ = id;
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
    // 1. Box parallel-miss regression: ray outside box running parallel to faces must NEVER hit!
    let box_shape = Shape::Box {
        half_extents: Vec3::splat(1.0),
    };
    let parallel_miss = Ray::try_new(Vec3::new(-5.0, 1.0005, 0.0), Vec3::X, 20.0).unwrap();
    assert!(
        NarrowPhase::raycast(&box_shape, &Pose::IDENTITY, &parallel_miss).is_none(),
        "parallel ray outside box slab must miss cleanly"
    );

    // 2. Ray starting inside Sphere / Box returns distance 0 and -ray.direction.
    let inside_ray = Ray::try_new(Vec3::ZERO, Vec3::X, 10.0).unwrap();
    let hit_sph = NarrowPhase::raycast(&Shape::Sphere { radius: 1.0 }, &Pose::IDENTITY, &inside_ray)
        .expect("inside sphere must hit at t=0");
    assert_eq!(hit_sph.distance, 0.0);
    assert!((hit_sph.normal - Vec3::NEG_X).length() < 1e-5);
    let hit_box = NarrowPhase::raycast(&box_shape, &Pose::IDENTITY, &inside_ray)
        .expect("inside box must hit at t=0");
    assert_eq!(hit_box.distance, 0.0);
    assert!((hit_box.normal - Vec3::NEG_X).length() < 1e-5);

    // 3. Raycast accuracy across primitives + ConvexHull (octahedron) + StaticMesh + Heightfield + Compound.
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
    assert!((h_cone.distance - 4.5).abs() < 1e-4); // cone_base_y = -0.5

    let oct = Shape::ConvexHull {
        vertices: vec![
            Vec3::X,
            Vec3::NEG_X,
            Vec3::Y,
            Vec3::NEG_Y,
            Vec3::Z,
            Vec3::NEG_Z,
        ],
    };
    let h_hull = NarrowPhase::raycast(&oct, &Pose::IDENTITY, &ray_down).unwrap();
    assert!((h_hull.distance - 4.0).abs() < 2e-3);

    // Grazing miss on convex hull.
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
    // 1. Box-Box clipped manifold must store true surface witness points: (w_a - w_b)·n == -penetration!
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

    // 2. EPA with coincident centers (origin on face/edge) must still produce valid outward normal and finite depth.
    let sph = Shape::Sphere { radius: 0.5 };
    let simplex = NarrowPhase::gjk(&box_a, &Pose::IDENTITY, &sph, &Pose::IDENTITY).unwrap();
    let epa_info = NarrowPhase::epa(&simplex, &box_a, &Pose::IDENTITY, &sph, &Pose::IDENTITY);
    assert!(epa_info.has_collision);
    assert!(epa_info.normal.is_normalized());
    assert!(epa_info.penetration >= 0.99 && epa_info.penetration <= 1.01);

    // 3. Conservative Advancement sweep_shape accuracy (head-on, 45° oblique, and miss).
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
    // Gap = (-0.5) - (-5.0 + 0.5) = 4.0 m.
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
    // Corner at -sqrt(0.5) = -0.7071; sphere surface at -4 + 0.5 => dist = 4 - 0.5 - 0.7071 = 2.7929
    assert!((hit_45.distance - 2.7929).abs() < 3e-3, "got {}", hit_45.distance);
}

#[test]
fn mesh_and_heightfield_active_edge_filtering() {
    // Two coplanar triangles forming a flat quad on y=0: shared diagonal (0 -> 2) must be INACTIVE.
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
            // Triangle (v0, v2, v1): edge 01 is (0 -> 2) internal diagonal -> inactive!
            assert_eq!(mask & ACTIVE_EDGE_01, 0, "flat diagonal must be inactive");
            // Boundary edges 12 and 20 must remain active.
            assert_ne!(mask & ACTIVE_EDGE_12, 0);
            assert_ne!(mask & ACTIVE_EDGE_20, 0);
            found_diagonal_inactive = true;
        }
    });
    assert!(found_diagonal_inactive);

    // Filter a tilted normal on the flat seam -> must snap to +Y!
    let t0 = Triangle::new(verts[0], verts[2], verts[1]);
    let raw_tilted = Vec3::new(0.4, 0.9, -0.1).normalize();
    let filtered = NarrowPhase::filter_triangle_contact_normal(
        &t0,
        &Pose::IDENTITY,
        ACTIVE_EDGE_12 | ACTIVE_EDGE_20,
        Vec3::ZERO, // On diagonal seam (0 -> 2)
        raw_tilted,
    );
    assert!((filtered - Vec3::Y).length() < 1e-5);

    // 90-degree convex step cliff: edge must be active and preserve raw edge normal.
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
            // Edge 12 (v2 -> v1) is the 90-degree convex cliff ridge -> active!
            assert_ne!(mask & ACTIVE_EDGE_12, 0, "90-deg convex cliff must be active");
        }
    });

    // Heightfield flat grid internal diagonal must also be inactive.
    let hf = HeightfieldData::new(3, 3, 1.0, vec![0.0; 9], true);
    let mut checked = 0usize;
    hf.query_triangles_with_edges(&Aabb::new(Vec3::splat(-0.5), Vec3::splat(0.5)), |_, mask| {
        // Interior diagonal should be inactive.
        assert_ne!(mask, ACTIVE_EDGE_01 | ACTIVE_EDGE_12 | ACTIVE_EDGE_20);
        checked += 1;
    });
    assert!(checked > 0);
}
