use baryon_collision::Shape;
use baryon_core::{BodyType, Pose};
use baryon_dynamics::PhysicsWorld;
use glam::Vec3;

fn run_drop_test(h: f32, e: f32, use_ccd: bool) -> f32 {
    let mut world = PhysicsWorld::new();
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
    world.set_body_material(ground, 0.0, e).unwrap();

    let ball = world
        .create_body(
            Pose::from_position(Vec3::new(0.0, h + 0.5, 0.0)),
            Shape::Sphere { radius: 0.5 },
        )
        .unwrap();
    world.set_body_mass(ball, 1.0).unwrap();
    world.set_body_material(ball, 0.0, e).unwrap();
    world.set_body_ccd(ball, use_ccd).unwrap();

    let mut max_post_bounce_y = 0.5_f32;
    let mut hit_ground = false;
    let max_steps = (((2.0 * h / 9.81).sqrt() * 2.5 * 60.0).ceil() as usize + 60).max(120);

    for _ in 0..max_steps {
        world.step(1.0 / 60.0);
        let pos = world.body_position(ball).unwrap();
        let vel = world.body_linear_velocity(ball).unwrap();
        if !hit_ground {
            if pos.y <= 0.51 || vel.y > 0.0 {
                hit_ground = true;
            }
        } else {
            if pos.y > max_post_bounce_y {
                max_post_bounce_y = pos.y;
            }
            if max_post_bounce_y > 0.52 && vel.y < -0.1 {
                break;
            }
        }
    }

    (max_post_bounce_y - 0.5) / h
}

#[test]
fn restitution_drops_e1_and_e05() {
    let heights = [1.0, 2.0, 3.0, 5.0, 8.0, 15.0];
    for &h in &heights {
        for use_ccd in [false, true] {
            let ratio_1 = run_drop_test(h, 1.0, use_ccd);
            assert!(
                (0.85..=1.05).contains(&ratio_1),
                "e=1.0 H={h} ccd={use_ccd} ratio={ratio_1}"
            );
            let ratio_05 = run_drop_test(h, 0.5, use_ccd);
            assert!(
                (0.20..=0.30).contains(&ratio_05),
                "e=0.5 H={h} ccd={use_ccd} ratio={ratio_05}"
            );
        }
    }
}

#[test]
fn momentum_conservation_1kg_sphere_vs_box() {
    for &v0 in &[4.0_f32, 6.0, 10.0, 20.0, 100.0] {
        for use_ccd in [false, true] {
            if !use_ccd && v0 > 10.0 {
                continue;
            }
            let mut world = PhysicsWorld::new();
            world.set_acceleration_field(Vec3::ZERO);

            let sphere = world
                .create_body(
                    Pose::from_position(Vec3::new(-2.0, 0.0, 0.0)),
                    Shape::Sphere { radius: 0.5 },
                )
                .unwrap();
            world.set_body_mass(sphere, 1.0).unwrap();
            world.set_body_material(sphere, 0.0, 0.0).unwrap();
            world.set_body_ccd(sphere, use_ccd).unwrap();
            world
                .set_body_linear_velocity(sphere, Vec3::new(v0, 0.0, 0.0))
                .unwrap();

            let box_h = world
                .create_body(
                    Pose::IDENTITY,
                    Shape::Box {
                        half_extents: Vec3::splat(0.5),
                    },
                )
                .unwrap();
            world.set_body_mass(box_h, 1.0).unwrap();
            world.set_body_material(box_h, 0.0, 0.0).unwrap();
            world.set_body_ccd(box_h, use_ccd).unwrap();

            let steps = (((2.5 / v0) * 60.0).ceil() as usize + 15).clamp(15, 120);
            for _ in 0..steps {
                world.step(1.0 / 60.0);
            }
            let box_vx = world.body_linear_velocity(box_h).unwrap().x;
            let expected = v0 * 0.5;
            assert!(
                box_vx >= expected * 0.92 && box_vx <= expected * 1.08,
                "v0={v0} ccd={use_ccd}: box_vx={box_vx}, expected={expected}"
            );
        }
    }
}

#[test]
fn restitution_damping_breakdown() {
    let measure_apex = |damping: f32| -> f32 {
        let mut world = PhysicsWorld::new();
        world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
        let ground = world
            .create_body(
                Pose::from_position(Vec3::new(0.0, -0.5, 0.0)),
                Shape::Box {
                    half_extents: Vec3::new(50.0, 0.5, 50.0),
                },
            )
            .unwrap();
        world.set_body_type(ground, BodyType::Static).unwrap();
        world.set_body_material(ground, 0.0, 0.8).unwrap();

        let ball = world
            .create_body(
                Pose::from_position(Vec3::new(0.0, 5.5, 0.0)),
                Shape::Sphere { radius: 0.5 },
            )
            .unwrap();
        world.set_body_mass(ball, 1.0).unwrap();
        world.set_body_material(ball, 0.0, 0.8).unwrap();
        world.set_body_ccd(ball, false).unwrap();
        world.set_body_damping(ball, damping, 0.0).unwrap();

        let mut was_moving_down = true;
        for _ in 0..200 {
            world.step(1.0 / 60.0);
            let pos = world.body_position(ball).unwrap();
            let vel = world.body_linear_velocity(ball).unwrap();
            if vel.y > 0.05 {
                was_moving_down = false;
            } else if !was_moving_down && vel.y <= 0.0 {
                return pos.y - 0.5;
            }
        }
        0.0
    };

    let apex_damped = measure_apex(0.05);
    let apex_undamped = measure_apex(0.0);
    assert!(
        (3.05..=3.17).contains(&apex_damped),
        "apex_damped={apex_damped}"
    );
    assert!(
        (3.20..=3.35).contains(&apex_undamped),
        "apex_undamped={apex_undamped}"
    );
    assert!(apex_undamped > apex_damped + 0.15);
}

#[test]
fn restitution_velocity_threshold() {
    let run_thresh = |drop_height: f32, restitution: f32| -> f32 {
        let mut world = PhysicsWorld::new();
        world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
        let ground = world
            .create_body(
                Pose::from_position(Vec3::new(0.0, -0.5, 0.0)),
                Shape::Box {
                    half_extents: Vec3::new(50.0, 0.5, 50.0),
                },
            )
            .unwrap();
        world.set_body_type(ground, BodyType::Static).unwrap();
        world.set_body_material(ground, 0.0, restitution).unwrap();

        let ball = world
            .create_body(
                Pose::from_position(Vec3::new(0.0, drop_height + 0.5, 0.0)),
                Shape::Sphere { radius: 0.5 },
            )
            .unwrap();
        world.set_body_material(ball, 0.0, restitution).unwrap();
        world.set_body_damping(ball, 0.0, 0.0).unwrap();

        let mut max_rebound = 0.0_f32;
        let mut contacted = false;
        for _ in 0..90 {
            world.step(1.0 / 60.0);
            let pos = world.body_position(ball).unwrap();
            let vel = world.body_linear_velocity(ball).unwrap();
            if !contacted && pos.y <= 0.51 {
                contacted = true;
            }
            if contacted && vel.y > 0.01 {
                max_rebound = max_rebound.max(pos.y - 0.5);
            }
        }
        max_rebound
    };

    assert!(run_thresh(0.03, 0.8) < 0.005);
    assert!(run_thresh(0.30, 0.8) > 0.05);
}
