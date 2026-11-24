use baryon_collision::Shape;
use baryon_core::{BodyType, Pose};
use baryon_dynamics::PhysicsWorld;
use glam::Vec3;

struct TowerResult {
    standing: bool,
    horizontal_dev: f32,
}

fn run_tower_test(
    n: usize,
    offset_odd_boxes: bool,
    velocity_iterations: usize,
    duration_seconds: f32,
) -> TowerResult {
    let mut world = PhysicsWorld::new();
    let mut settings = world.settings().clone();
    settings.enable_sleeping = false;
    settings.velocity_iterations = velocity_iterations;
    world.set_settings(settings);
    world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));

    let ground = world
        .create_body(
            Pose::from_position(Vec3::new(0.0, -0.5, 0.0)),
            Shape::Box {
                half_extents: Vec3::new(10.0, 0.5, 10.0),
            },
        )
        .unwrap();
    world.set_body_type(ground, BodyType::Static).unwrap();
    world.set_body_material(ground, 0.6, 0.0).unwrap();

    let mut boxes = Vec::with_capacity(n);
    for b in 0..n {
        let x = if offset_odd_boxes && (b % 2 == 1) {
            0.01
        } else {
            0.0
        };
        let y = 0.5 + (b as f32) * 1.0;
        let box_h = world
            .create_body(
                Pose::from_position(Vec3::new(x, y, 0.0)),
                Shape::Box {
                    half_extents: Vec3::splat(0.5),
                },
            )
            .unwrap();
        world.set_body_material(box_h, 0.6, 0.0).unwrap();
        boxes.push(box_h);
    }

    let steps = (duration_seconds * 60.0).round() as usize;
    for _ in 0..steps {
        world.step(1.0 / 60.0);
    }

    let top_pos = world.body_position(*boxes.last().unwrap()).unwrap();
    let expected_top_y = 0.5 + ((n - 1) as f32) * 1.0;
    let height_diff = expected_top_y - top_pos.y;
    let horizontal_dev = (top_pos.x * top_pos.x + top_pos.z * top_pos.z).sqrt();
    let standing = height_diff < 0.25 && horizontal_dev < 0.5;
    TowerResult {
        standing,
        horizontal_dev,
    }
}

#[test]
fn aligned_towers_n2_to_n12_remain_standing() {
    for n in 2..=12 {
        let res = run_tower_test(n, false, 12, 15.0);
        assert!(
            res.standing,
            "Aligned tower n={n} collapsed (horiz_dev={})",
            res.horizontal_dev
        );
    }
}

#[test]
fn offset_tower_n8_remains_standing() {
    let res = run_tower_test(8, true, 12, 15.0);
    assert!(res.standing, "Offset n=8 tower collapsed");
    assert!(
        res.horizontal_dev <= 0.05,
        "Offset n=8 horizontal_dev={} exceeded 0.05m",
        res.horizontal_dev
    );
}

#[test]
fn tower_iteration_invariance() {
    for v_iters in [12, 20, 40] {
        let res = run_tower_test(8, false, v_iters, 15.0);
        assert!(res.standing, "n=8 tower collapsed at v_iters={v_iters}");
        assert!(
            res.horizontal_dev <= 0.1,
            "n=8 tower horizontal_dev={} exceeded 0.1m at v_iters={v_iters}",
            res.horizontal_dev
        );
    }
}
