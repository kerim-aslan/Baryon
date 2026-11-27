//! Basic 3D box stacking, spatial raycast, and snapshot round-trip using `baryon::prelude::*`.

use baryon::prelude::*;

fn main() {
    let mut world = PhysicsWorld::new();
    world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));

    let mut settings = world.settings().clone();
    settings.thread_count = 4;
    world.set_settings(settings);

    // Static ground plane
    world
        .create_body_desc(BodyDesc {
            pose: Pose::from_position(Vec3::new(0.0, -0.5, 0.0)),
            shape: Shape::Box {
                half_extents: Vec3::new(15.0, 0.5, 15.0),
            },
            body_type: BodyType::Static,
            friction: 0.6,
            ..Default::default()
        })
        .unwrap();

    // 5-box vertical tower
    let mut stack = Vec::new();
    for i in 0..5 {
        let h = world
            .create_body_desc(BodyDesc {
                pose: Pose::from_position(Vec3::new(0.0, 0.5 + i as f32, 0.0)),
                shape: Shape::Box {
                    half_extents: Vec3::splat(0.5),
                },
                friction: 0.6,
                ..Default::default()
            })
            .unwrap();
        stack.push(h);
    }

    for _ in 0..180 {
        world.step(1.0 / 60.0);
    }

    let top_pos = world.body_position(stack[4]).unwrap();
    let sleeping = world.is_body_sleeping(stack[4]).unwrap();
    println!(
        "Top box settled at y={:.4} m (sleeping={sleeping})",
        top_pos.y
    );

    if let Some(hit) = world.raycast(Vec3::new(0.0, 10.0, 0.0), Vec3::NEG_Y, 20.0, u32::MAX) {
        println!(
            "Downward ray hit {:?} at distance {:.3} m",
            hit.body, hit.distance
        );
    }

    let snapshot = world.save_snapshot();
    let json = serde_json::to_string(&snapshot).unwrap();
    println!("Serialized snapshot size: {} bytes", json.len());
}
