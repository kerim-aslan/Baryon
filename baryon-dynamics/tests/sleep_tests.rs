use baryon_collision::Shape;
use baryon_core::{BodyType, Pose};
use baryon_dynamics::PhysicsWorld;
use glam::Vec3;

fn setup_ground(world: &mut PhysicsWorld) {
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
}

#[test]
fn resting_shapes_sleep_within_90_steps() {
    for (name, shape, y) in [
        (
            "box",
            Shape::Box {
                half_extents: Vec3::splat(0.5),
            },
            0.6,
        ),
        ("sphere", Shape::Sphere { radius: 0.5 }, 0.6),
        (
            "capsule",
            Shape::Capsule {
                radius: 0.3,
                height: 1.0,
            },
            0.85,
        ),
    ] {
        let mut world = PhysicsWorld::new();
        setup_ground(&mut world);
        let b = world
            .create_body(Pose::from_position(Vec3::new(0.0, y, 0.0)), shape)
            .unwrap();
        let mut slept = None;
        for i in 0..600 {
            world.step(1.0 / 60.0);
            if slept.is_none() && world.is_body_sleeping(b).unwrap() {
                slept = Some(i);
                break;
            }
        }
        let step = slept.expect("body should sleep");
        assert!(step <= 90, "{name} slept too late at step {step}");
    }
}

#[test]
fn tower_sleeps_within_90_steps() {
    let mut world = PhysicsWorld::new();
    setup_ground(&mut world);
    let mut tower = Vec::new();
    for j in 0..8 {
        let b = world
            .create_body(
                Pose::from_position(Vec3::new(0.0, 0.5 + j as f32, 0.0)),
                Shape::Box {
                    half_extents: Vec3::splat(0.5),
                },
            )
            .unwrap();
        tower.push(b);
    }
    let mut all_slept = None;
    for i in 0..600 {
        world.step(1.0 / 60.0);
        if all_slept.is_none()
            && tower
                .iter()
                .all(|&b| world.is_body_sleeping(b).unwrap())
        {
            all_slept = Some(i);
            break;
        }
    }
    let step = all_slept.expect("tower should sleep");
    assert!(step <= 90, "tower slept too late at step {step}");
}

#[test]
fn sleep_frequency_independence_30hz_and_120hz() {
    for (hz, max_steps) in [(30.0_f32, 45usize), (120.0_f32, 180usize)] {
        let mut world = PhysicsWorld::new();
        let mut s = world.settings().clone();
        s.fixed_time_step = 1.0 / hz;
        world.set_settings(s);
        setup_ground(&mut world);

        let b = world
            .create_body(
                Pose::from_position(Vec3::new(0.0, 0.6, 0.0)),
                Shape::Box {
                    half_extents: Vec3::splat(0.5),
                },
            )
            .unwrap();
        let mut slept = None;
        for i in 0..600 {
            world.step(1.0 / hz);
            if slept.is_none() && world.is_body_sleeping(b).unwrap() {
                slept = Some(i);
                break;
            }
        }
        let step = slept.unwrap_or(9999);
        assert!(step <= max_steps, "{hz}Hz slept at step {step} > {max_steps}");
    }
}

#[test]
fn wake_on_projectile_destroy_underneath_and_api() {
    // 1. Wake on projectile
    {
        let mut world = PhysicsWorld::new();
        setup_ground(&mut world);
        let target = world
            .create_body(
                Pose::from_position(Vec3::new(0.0, 0.5, 0.0)),
                Shape::Box {
                    half_extents: Vec3::splat(0.5),
                },
            )
            .unwrap();
        for _ in 0..90 {
            world.step(1.0 / 60.0);
        }
        assert!(world.is_body_sleeping(target).unwrap());

        let bullet = world
            .create_body(
                Pose::from_position(Vec3::new(-5.0, 0.5, 0.0)),
                Shape::Sphere { radius: 0.2 },
            )
            .unwrap();
        world
            .set_body_linear_velocity(bullet, Vec3::new(50.0, 0.0, 0.0))
            .unwrap();

        let mut woke = false;
        for _ in 0..20 {
            world.step(1.0 / 60.0);
            if !world.is_body_sleeping(target).unwrap() {
                woke = true;
                break;
            }
        }
        assert!(woke);
    }

    // 2. Wake on destroy underneath
    {
        let mut world = PhysicsWorld::new();
        setup_ground(&mut world);
        let b1 = world
            .create_body(
                Pose::from_position(Vec3::new(0.0, 0.5, 0.0)),
                Shape::Box {
                    half_extents: Vec3::splat(0.5),
                },
            )
            .unwrap();
        let b2 = world
            .create_body(
                Pose::from_position(Vec3::new(0.0, 1.5, 0.0)),
                Shape::Box {
                    half_extents: Vec3::splat(0.5),
                },
            )
            .unwrap();
        for _ in 0..90 {
            world.step(1.0 / 60.0);
        }
        assert!(world.is_body_sleeping(b1).unwrap());
        assert!(world.is_body_sleeping(b2).unwrap());

        world.destroy_body(b1).unwrap();
        world.step(1.0 / 60.0);
        assert!(!world.is_body_sleeping(b2).unwrap());

        for _ in 0..60 {
            world.step(1.0 / 60.0);
        }
        assert!(world.body_position(b2).unwrap().y < 0.7);
    }

    // 3. Wake on API calls
    {
        let mut world = PhysicsWorld::new();
        setup_ground(&mut world);
        let b = world
            .create_body(
                Pose::from_position(Vec3::new(0.0, 0.5, 0.0)),
                Shape::Box {
                    half_extents: Vec3::splat(0.5),
                },
            )
            .unwrap();
        for _ in 0..90 {
            world.step(1.0 / 60.0);
        }
        assert!(world.is_body_sleeping(b).unwrap());
        world.apply_linear_impulse(b, Vec3::Y).unwrap();
        assert!(!world.is_body_sleeping(b).unwrap());

        for _ in 0..90 {
            world.step(1.0 / 60.0);
        }
        assert!(world.is_body_sleeping(b).unwrap());
        world
            .set_body_linear_velocity(b, Vec3::new(0.5, 0.0, 0.0))
            .unwrap();
        assert!(!world.is_body_sleeping(b).unwrap());

        for _ in 0..90 {
            world.step(1.0 / 60.0);
        }
        assert!(world.is_body_sleeping(b).unwrap());
        world.apply_force(b, Vec3::new(0.0, 50.0, 0.0)).unwrap();
        assert!(!world.is_body_sleeping(b).unwrap());
    }
}
