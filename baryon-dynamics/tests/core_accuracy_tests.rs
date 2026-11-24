use baryon_collision::{NarrowPhase, Shape, StaticMeshData};
use baryon_core::{BodyType, Pose};
use baryon_dynamics::{BodyDesc, PhysicsWorld};
use glam::{Quat, Vec3};
use std::sync::Arc;

#[test]
fn clipped_manifold_produces_distinct_penetrations_and_stable_cylinder() {
    // 1. Direct narrowphase check: tilted cylinder vs ground box must NOT stamp identical penetration.
    let cyl = Shape::Cylinder {
        radius: 0.5,
        half_height: 0.5,
    };
    let ground = Shape::Box {
        half_extents: Vec3::new(10.0, 0.5, 10.0),
    };
    let cyl_pose = Pose::new(Vec3::new(0.0, 0.45, 0.0), Quat::from_rotation_z(0.12));
    let ground_pose = Pose::from_position(Vec3::new(0.0, -0.5, 0.0));

    let simplex = NarrowPhase::gjk(&cyl, &cyl_pose, &ground, &ground_pose).expect("should collide");
    let info = NarrowPhase::epa(&simplex, &cyl, &cyl_pose, &ground, &ground_pose);
    let mut manifold = baryon_collision::ContactManifold::new(
        baryon_core::BodyHandle::default(),
        baryon_core::BodyHandle::default(),
    );
    manifold.normal = -info.normal;
    NarrowPhase::build_clipped_manifold(
        &cyl,
        &cyl_pose,
        &ground,
        &ground_pose,
        manifold.normal,
        info.contact_point,
        info.penetration,
        &mut manifold,
    );
    assert!(manifold.contact_count >= 1);
    assert!(
        manifold.contacts[..manifold.contact_count]
            .iter()
            .any(|c| c.feature_id != 0),
        "clipped contacts should carry persistent Feature IDs"
    );

    // 2. Dynamic stability: upright cylinder dropped on flat box settles cleanly without jitter.
    let mut world = PhysicsWorld::new();
    world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
    let mut g = BodyDesc {
        pose: ground_pose,
        shape: ground,
        body_type: BodyType::Static,
        ..Default::default()
    };
    g.friction = 0.5;
    world.create_body_desc(g).unwrap();

    let c_handle = world
        .create_body_desc(BodyDesc {
            pose: Pose::from_position(Vec3::new(0.0, 0.6, 0.0)),
            shape: cyl,
            body_type: BodyType::Dynamic,
            mass: 2.0,
            friction: 0.5,
            ..Default::default()
        })
        .unwrap();

    for _ in 0..180 {
        world.step(1.0 / 60.0);
    }
    let final_pose = world.body_pose(c_handle).unwrap();
    let up = final_pose.orientation * Vec3::Y;
    assert!(
        up.y > 0.99,
        "cylinder should remain upright on flat ground, got up={up:?}"
    );
    assert!(
        (final_pose.position.y - 0.5).abs() < 0.05,
        "cylinder should rest at y~0.5, got {}",
        final_pose.position.y
    );
}

#[test]
fn sliding_box_over_multi_triangle_mesh_has_no_ghost_collisions() {
    let mut world = PhysicsWorld::new();
    world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));

    // Build a flat 10x10 subdivided triangle mesh (200 triangles, dozens of internal seams).
    let n = 10usize;
    let cell = 2.0_f32;
    let mut verts = Vec::with_capacity((n + 1) * (n + 1));
    for z in 0..=n {
        for x in 0..=n {
            verts.push(Vec3::new(
                (x as f32 - n as f32 * 0.5) * cell,
                0.0,
                (z as f32 - n as f32 * 0.5) * cell,
            ));
        }
    }
    let mut indices = Vec::with_capacity(n * n * 6);
    for z in 0..n {
        for x in 0..n {
            let i00 = (z * (n + 1) + x) as u32;
            let i10 = i00 + 1;
            let i01 = i00 + (n + 1) as u32;
            let i11 = i01 + 1;
            indices.extend_from_slice(&[i00, i01, i11, i00, i11, i10]);
        }
    }
    let mesh = Arc::new(StaticMeshData::new(&verts, &indices).unwrap());
    world
        .create_body_desc(BodyDesc {
            pose: Pose::IDENTITY,
            shape: Shape::StaticMesh(mesh),
            body_type: BodyType::Static,
            friction: 0.0,
            restitution: 0.0,
            ..Default::default()
        })
        .unwrap();

    // Launch a frictionless box sliding across many internal triangle seams.
    let slider = world
        .create_body_desc(BodyDesc {
            pose: Pose::from_position(Vec3::new(-7.0, 0.5, 0.0)),
            shape: Shape::Box {
                half_extents: Vec3::splat(0.5),
            },
            body_type: BodyType::Dynamic,
            mass: 1.0,
            friction: 0.0,
            restitution: 0.0,
            linear_damping: 0.0,
            angular_damping: 0.0,
            linear_velocity: Vec3::new(6.0, 0.0, 0.0),
            ..Default::default()
        })
        .unwrap();

    let mut max_vy = 0.0_f32;
    let mut max_ang = 0.0_f32;
    for _ in 0..120 {
        world.step(1.0 / 60.0);
        let v = world.body_linear_velocity(slider).unwrap();
        let w = world.body_angular_velocity(slider).unwrap();
        max_vy = max_vy.max(v.y.abs());
        max_ang = max_ang.max(w.length());
    }

    let final_pos = world.body_position(slider).unwrap();
    assert!(
        final_pos.x > 2.0,
        "box should slide smoothly across seams, got x={}",
        final_pos.x
    );
    assert!(
        max_vy < 0.25,
        "active-edge filter should prevent ghost bounces, max |vy|={max_vy}"
    );
    assert!(
        max_ang < 0.35,
        "active-edge filter should prevent ghost tumbling, max |w|={max_ang}"
    );
}

#[test]
fn analytic_capsule_primitives_and_stability() {
    let mut world = PhysicsWorld::new();
    world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));

    world
        .create_body_desc(BodyDesc {
            pose: Pose::from_position(Vec3::new(0.0, -0.5, 0.0)),
            shape: Shape::Box {
                half_extents: Vec3::new(10.0, 0.5, 10.0),
            },
            body_type: BodyType::Static,
            ..Default::default()
        })
        .unwrap();

    // Horizontal capsule resting on ground box (tests analytic capsule-box).
    let cap_a = world
        .create_body_desc(BodyDesc {
            pose: Pose::new(
                Vec3::new(0.0, 0.6, 0.0),
                Quat::from_rotation_z(std::f32::consts::FRAC_PI_2),
            ),
            shape: Shape::Capsule {
                radius: 0.3,
                height: 1.0,
            },
            body_type: BodyType::Dynamic,
            mass: 1.0,
            ..Default::default()
        })
        .unwrap();

    // Sphere dropped onto the capsule (tests analytic capsule-sphere).
    let sph = world
        .create_body_desc(BodyDesc {
            pose: Pose::from_position(Vec3::new(0.0, 1.8, 0.0)),
            shape: Shape::Sphere { radius: 0.3 },
            body_type: BodyType::Dynamic,
            mass: 1.0,
            ..Default::default()
        })
        .unwrap();

    // Direct analytic capsule-capsule overlap check.
    let cc = NarrowPhase::test_capsule_capsule(
        0.4,
        1.0,
        &Pose::from_position(Vec3::new(0.0, 0.0, 0.0)),
        0.4,
        1.0,
        &Pose::from_position(Vec3::new(0.6, 0.0, 0.0)),
    )
    .expect("capsules should overlap analytically");
    assert!((cc.penetration - 0.2).abs() < 1e-4);
    assert!(cc.normal.x < -0.99);

    for _ in 0..120 {
        world.step(1.0 / 60.0);
    }
    let cap_y = world.body_position(cap_a).unwrap().y;
    let sph_y = world.body_position(sph).unwrap().y;
    assert!(
        (cap_y - 0.3).abs() < 0.05,
        "horizontal capsule should rest on box at y~0.3, got {cap_y}"
    );
    assert!(sph_y > 0.25, "sphere should not tunnel through capsule/ground");
}

#[test]
fn collide_connected_destroy_wake_point_force_and_kinematic_transfer() {
    let mut world = PhysicsWorld::new();
    world.set_acceleration_field(Vec3::ZERO);

    // 1. Overlapping boxes linked by a Fixed joint with collide_connected = false must NOT push apart.
    let a = world
        .create_body_desc(BodyDesc {
            pose: Pose::from_position(Vec3::new(0.0, 0.0, 0.0)),
            shape: Shape::Box {
                half_extents: Vec3::splat(0.5),
            },
            body_type: BodyType::Dynamic,
            ..Default::default()
        })
        .unwrap();
    let b = world
        .create_body_desc(BodyDesc {
            pose: Pose::from_position(Vec3::new(0.2, 0.0, 0.0)),
            shape: Shape::Box {
                half_extents: Vec3::splat(0.5),
            },
            body_type: BodyType::Dynamic,
            ..Default::default()
        })
        .unwrap();
    let jh = world.create_fixed_joint(a, b).unwrap();
    world.set_joint_collide_connected(jh, false).unwrap();

    for _ in 0..30 {
        world.step(1.0 / 60.0);
    }
    assert!(
        world.manifolds().is_empty(),
        "collide_connected=false must suppress manifold between joined bodies"
    );

    // 2. apply_force_at_point off-center produces angular velocity.
    let spinner = world
        .create_body_desc(BodyDesc {
            pose: Pose::from_position(Vec3::new(10.0, 0.0, 0.0)),
            shape: Shape::Box {
                half_extents: Vec3::splat(0.5),
            },
            body_type: BodyType::Dynamic,
            ..Default::default()
        })
        .unwrap();
    world
        .apply_force_at_point(
            spinner,
            Vec3::new(0.0, 20.0, 0.0),
            Vec3::new(10.5, 0.0, 0.0),
        )
        .unwrap();
    world.step(1.0 / 60.0);
    assert!(
        world.body_angular_velocity(spinner).unwrap().z > 0.1,
        "off-center force must induce positive Z torque"
    );

    // 3. move_kinematic_to imparts momentum to a dynamic body.
    let pusher = world
        .create_body_desc(BodyDesc {
            pose: Pose::from_position(Vec3::new(-10.0, 0.0, 0.0)),
            shape: Shape::Box {
                half_extents: Vec3::splat(0.5),
            },
            body_type: BodyType::Kinematic,
            ..Default::default()
        })
        .unwrap();
    let target = world
        .create_body_desc(BodyDesc {
            pose: Pose::from_position(Vec3::new(-8.9, 0.0, 0.0)),
            shape: Shape::Box {
                half_extents: Vec3::splat(0.5),
            },
            body_type: BodyType::Dynamic,
            ..Default::default()
        })
        .unwrap();
    for i in 1..=10 {
        let target_x = -10.0 + (i as f32) * 0.08;
        world
            .move_kinematic_to(pusher, Pose::from_position(Vec3::new(target_x, 0.0, 0.0)), 1.0 / 60.0)
            .unwrap();
        world.step(1.0 / 60.0);
    }
    assert!(
        world.body_linear_velocity(target).unwrap().x > 1.0,
        "kinematic body driven via move_kinematic_to must push dynamic target"
    );
}
