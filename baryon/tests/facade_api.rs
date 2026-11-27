use baryon::prelude::*;

#[test]
fn single_crate_prelude_end_to_end() {
    let mut world = PhysicsWorld::new();
    world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));

    let ground = world
        .create_body_desc(BodyDesc {
            pose: Pose::from_position(Vec3::new(0.0, -0.5, 0.0)),
            shape: Shape::Box {
                half_extents: Vec3::new(10.0, 0.5, 10.0),
            },
            body_type: BodyType::Static,
            friction: 0.6,
            ..Default::default()
        })
        .unwrap();

    let box_handle = world
        .create_body_desc(BodyDesc {
            pose: Pose::from_position(Vec3::new(0.0, 2.0, 0.0)),
            shape: Shape::Box {
                half_extents: Vec3::splat(0.5),
            },
            friction: 0.6,
            ..Default::default()
        })
        .unwrap();

    for _ in 0..180 {
        world.step(1.0 / 60.0);
    }

    let pos = world.body_position(box_handle).unwrap();
    assert!((pos.y - 0.5).abs() < 0.02, "expected box resting at y=0.5, got {}", pos.y);

    let hit = world
        .raycast(Vec3::new(0.0, 5.0, 0.0), Vec3::NEG_Y, 10.0, u32::MAX)
        .expect("ray should hit box");
    assert_eq!(hit.body, Some(box_handle));
    assert_ne!(hit.body, Some(ground));

    let snap = world.save_snapshot();
    let mut restored = PhysicsWorld::new();
    restored.load_snapshot(&snap);
    assert_eq!(restored.body_position(box_handle).unwrap(), pos);
}
