use baryon_collision::{CollisionEvent, Shape};
use baryon_core::{BodyType, CollisionFilter, Pose};
use baryon_dynamics::{BodyDesc, PhysicsWorld, WorldSnapshot};
use glam::{Quat, Vec3};

#[test]
fn snapshot_and_json_roundtrip_bit_identical() {
    let build = || {
        let mut world = PhysicsWorld::new();
        world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
        let ground = world
            .create_body(
                Pose::from_position(Vec3::new(0.0, -0.5, 0.0)),
                Shape::Box {
                    half_extents: Vec3::new(20.0, 0.5, 20.0),
                },
            )
            .unwrap();
        world.set_body_type(ground, BodyType::Static).unwrap();
        let b1 = world
            .create_body(
                Pose::from_position(Vec3::new(0.0, 3.0, 0.0)),
                Shape::Box {
                    half_extents: Vec3::splat(0.5),
                },
            )
            .unwrap();
        let b2 = world
            .create_body(
                Pose::from_position(Vec3::new(0.2, 4.5, 0.0)),
                Shape::Sphere { radius: 0.4 },
            )
            .unwrap();
        (world, b1, b2)
    };

    let (mut w1, b1, b2) = build();
    for _ in 0..30 {
        w1.step(1.0 / 60.0);
    }

    let snap = w1.save_snapshot();
    let json = serde_json::to_string(&snap).unwrap();
    let decoded: WorldSnapshot = serde_json::from_str(&json).unwrap();

    for _ in 0..45 {
        w1.step(1.0 / 60.0);
    }

    let mut w2 = PhysicsWorld::new();
    w2.load_snapshot(&decoded);
    for _ in 0..45 {
        w2.step(1.0 / 60.0);
    }

    assert_eq!(w1.body_position(b1).unwrap(), w2.body_position(b1).unwrap());
    assert_eq!(w1.body_position(b2).unwrap(), w2.body_position(b2).unwrap());
    assert_eq!(
        w1.body_linear_velocity(b1).unwrap(),
        w2.body_linear_velocity(b1).unwrap()
    );
}

#[test]
fn single_thread_vs_multi_thread_determinism() {
    let run_scene = |threads: usize| -> Vec<Vec3> {
        let mut world = PhysicsWorld::new();
        let mut settings = world.settings().clone();
        settings.thread_count = threads;
        world.set_settings(settings);
        world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));

        let ground = world
            .create_body(
                Pose::from_position(Vec3::new(0.0, -0.5, 0.0)),
                Shape::Box {
                    half_extents: Vec3::new(100.0, 0.5, 100.0),
                },
            )
            .unwrap();
        world.set_body_type(ground, BodyType::Static).unwrap();

        let mut bodies = Vec::new();
        for island in 0..6 {
            for h in 0..4 {
                let x = (island as f32) * 5.0;
                let y = 0.5 + (h as f32) * 1.05;
                let b = world
                    .create_body(
                        Pose::from_position(Vec3::new(x, y, 0.0)),
                        Shape::Box {
                            half_extents: Vec3::splat(0.5),
                        },
                    )
                    .unwrap();
                bodies.push(b);
            }
        }
        for _ in 0..120 {
            world.step(1.0 / 60.0);
        }
        bodies
            .into_iter()
            .map(|h| world.body_position(h).unwrap())
            .collect()
    };

    let p1 = run_scene(1);
    let p4 = run_scene(4);
    assert_eq!(p1, p4);
}

#[test]
fn generation_aware_pair_key_prevents_stale_manifold_reuse() {
    let mut world = PhysicsWorld::new();
    let ground = world
        .create_body(
            Pose::from_position(Vec3::new(0.0, -0.5, 0.0)),
            Shape::Box {
                half_extents: Vec3::new(20.0, 0.5, 20.0),
            },
        )
        .unwrap();
    world.set_body_type(ground, BodyType::Static).unwrap();

    let old_ball = world
        .create_body(
            Pose::from_position(Vec3::new(0.0, 0.4, 0.0)),
            Shape::Sphere { radius: 0.5 },
        )
        .unwrap();
    world.step(1.0 / 60.0);
    assert!(!world.contacts_for_body(old_ball).is_empty());

    // Destroy and immediately spawn a new body at the exact same slot.
    world.destroy_body(old_ball).unwrap();
    let new_ball = world
        .create_body(
            Pose::from_position(Vec3::new(0.0, 0.4, 0.0)),
            Shape::Sphere { radius: 0.5 },
        )
        .unwrap();
    assert_ne!(old_ball, new_ball);

    world.step(1.0 / 60.0);
    let has_enter = world.last_collision_events().iter().any(|ev| {
        matches!(
            ev,
            CollisionEvent::CollisionEnter { body_a, body_b, .. }
                if (*body_a == new_ball && *body_b == ground)
                    || (*body_b == new_ball && *body_a == ground)
        )
    });
    assert!(
        has_enter,
        "Recycled slot must emit fresh CollisionEnter rather than reusing dead entity's manifold"
    );
}

#[test]
fn filter_32bit_upper_layers_and_spatial_queries_and_hierarchy() {
    let mut world = PhysicsWorld::new();

    // Default mask is 0xFFFF_FFFF, so layer 1 << 20 must collide with default bodies.
    let upper = world
        .create_body_desc(BodyDesc {
            pose: Pose::from_position(Vec3::new(0.0, 0.0, 0.0)),
            shape: Shape::Sphere { radius: 1.0 },
            body_type: BodyType::Static,
            filter: CollisionFilter {
                layer: 1 << 20,
                mask: 0xFFFF_FFFF,
            },
            ..Default::default()
        })
        .unwrap();
    let probe = world
        .create_body(
            Pose::from_position(Vec3::new(0.5, 0.0, 0.0)),
            Shape::Sphere { radius: 1.0 },
        )
        .unwrap();
    world.step(1.0 / 60.0);
    assert!(!world.contacts_for_body(probe).is_empty());

    // Raycast & raycast_all
    let hit = world
        .raycast(Vec3::new(-5.0, 0.0, 0.0), Vec3::X, 20.0, 1 << 20)
        .expect("layer 1<<20 should be raycastable");
    assert_eq!(hit.body, Some(upper));
    assert!((hit.distance - 4.0).abs() < 1e-3);

    let all_hits = world.raycast_all(Vec3::new(-5.0, 0.0, 0.0), Vec3::X, 20.0, 0xFFFF_FFFF);
    assert_eq!(all_hits.len(), 2);

    // Overlap & Sweep
    let ov = world.overlap_sphere(Vec3::ZERO, 0.5, 1 << 20);
    assert_eq!(ov, vec![upper]);

    let sw = world
        .sweep_sphere(Vec3::new(-5.0, 0.0, 0.0), 0.5, Vec3::X, 20.0, 1 << 20)
        .expect("sweep should hit upper layer sphere");
    assert_eq!(sw.body, Some(upper));
    assert!((sw.distance - 3.5).abs() < 0.05);

    // Hierarchy propagation
    let parent = world
        .create_body(
            Pose::from_position(Vec3::new(10.0, 0.0, 0.0)),
            Shape::Box {
                half_extents: Vec3::splat(0.5),
            },
        )
        .unwrap();
    world.set_body_type(parent, BodyType::Kinematic).unwrap();
    let child = world
        .create_body(Pose::IDENTITY, Shape::Sphere { radius: 0.2 })
        .unwrap();
    world.set_body_type(child, BodyType::Kinematic).unwrap();
    world
        .set_body_parent(child, Some(parent), Vec3::new(0.0, 2.0, 0.0), Quat::IDENTITY)
        .unwrap();
    world
        .set_body_pose(
            parent,
            Pose::new(
                Vec3::new(10.0, 0.0, 0.0),
                Quat::from_axis_angle(Vec3::Z, std::f32::consts::FRAC_PI_2),
            ),
        )
        .unwrap();
    world.step(1.0 / 60.0);
    let cpos = world.body_position(child).unwrap();
    assert!((cpos - Vec3::new(8.0, 0.0, 0.0)).length() < 1e-3);
}
