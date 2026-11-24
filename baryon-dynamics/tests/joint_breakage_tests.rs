use baryon_collision::Shape;
use baryon_core::{BodyType, PhysicsError, Pose};
use baryon_dynamics::{JointKind, PhysicsWorld};
use glam::Vec3;

#[test]
fn cantilever_fixed_joint_breakage() {
    let mut world = PhysicsWorld::new();
    world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));

    let anchor = world
        .create_body(
            Pose::from_position(Vec3::new(0.0, 10.0, 0.0)),
            Shape::Box {
                half_extents: Vec3::splat(0.2),
            },
        )
        .unwrap();
    world.set_body_type(anchor, BodyType::Static).unwrap();

    let beam = world
        .create_body(
            Pose::from_position(Vec3::new(1.5, 10.0, 0.0)),
            Shape::Box {
                half_extents: Vec3::new(0.5, 0.1, 0.1),
            },
        )
        .unwrap();
    world.set_body_mass(beam, 1.0).unwrap();

    let j = world.create_fixed_joint(anchor, beam).unwrap();
    world.set_joint_break_force(j, 50.0, 1e10).unwrap();

    for _ in 0..60 {
        world.step(1.0 / 60.0);
    }
    assert!(!world.is_joint_broken(j).unwrap());

    world.set_body_mass(beam, 25.0).unwrap();
    let mut broken_event = None;
    for _ in 0..30 {
        world.step(1.0 / 60.0);
        if !world.last_joint_break_events().is_empty() {
            broken_event = Some(world.last_joint_break_events()[0]);
            break;
        }
    }
    let ev = broken_event.expect("fixed joint should break under 25kg load");
    assert_eq!(ev.joint, j);
    assert_eq!(ev.body_a, anchor);
    assert_eq!(ev.body_b, beam);
    assert!(ev.break_impulse > 0.0);
    assert!(world.is_joint_broken(j).unwrap());

    let y_before = world.body_position(beam).unwrap().y;
    for _ in 0..60 {
        world.step(1.0 / 60.0);
    }
    assert!(world.body_position(beam).unwrap().y < y_before - 1.0);
}

#[test]
fn tensile_distance_joint_breakage() {
    let mut world = PhysicsWorld::new();
    world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));

    let ceiling = world
        .create_body(
            Pose::from_position(Vec3::new(0.0, 15.0, 0.0)),
            Shape::Box {
                half_extents: Vec3::splat(0.2),
            },
        )
        .unwrap();
    world.set_body_type(ceiling, BodyType::Static).unwrap();

    let weight = world
        .create_body(
            Pose::from_position(Vec3::new(0.0, 12.0, 0.0)),
            Shape::Sphere { radius: 0.3 },
        )
        .unwrap();
    world.set_body_mass(weight, 2.0).unwrap();

    let j = world.create_distance_joint(ceiling, weight, 3.0).unwrap();
    world.set_joint_break_force(j, 100.0, 1e10).unwrap();

    for _ in 0..60 {
        world.step(1.0 / 60.0);
    }
    assert!(!world.is_joint_broken(j).unwrap());

    world.set_body_mass(weight, 40.0).unwrap();
    let mut broke = false;
    for _ in 0..30 {
        world.step(1.0 / 60.0);
        if world.is_joint_broken(j).unwrap() {
            broke = true;
            break;
        }
    }
    assert!(broke);
}

#[test]
fn revolute_torque_breakage_and_ball_socket_integrity() {
    let mut world = PhysicsWorld::new();
    world.set_acceleration_field(Vec3::ZERO);

    let base = world
        .create_body(
            Pose::from_position(Vec3::new(0.0, 5.0, 0.0)),
            Shape::Box {
                half_extents: Vec3::splat(0.2),
            },
        )
        .unwrap();
    world.set_body_type(base, BodyType::Static).unwrap();

    let lever = world
        .create_body(
            Pose::from_position(Vec3::new(1.0, 5.0, 0.0)),
            Shape::Box {
                half_extents: Vec3::new(0.5, 0.1, 0.1),
            },
        )
        .unwrap();

    let rev = world
        .create_revolute_joint(
            base,
            lever,
            Vec3::ZERO,
            Vec3::new(-1.0, 0.0, 0.0),
            Vec3::Y,
            Vec3::Y,
        )
        .unwrap();
    world.set_joint_break_force(rev, 1e10, 20.0).unwrap();
    world.step(1.0 / 60.0);
    assert!(!world.is_joint_broken(rev).unwrap());

    world
        .set_body_angular_velocity(lever, Vec3::new(100.0, 0.0, 0.0))
        .unwrap();
    world.step(1.0 / 60.0);
    assert!(world.is_joint_broken(rev).unwrap());
    assert_eq!(world.last_joint_break_events().len(), 1);

    // Ball-socket unbroken integrity
    let mut w2 = PhysicsWorld::new();
    w2.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
    let a = w2
        .create_body(
            Pose::from_position(Vec3::new(0.0, 10.0, 0.0)),
            Shape::Box {
                half_extents: Vec3::splat(0.2),
            },
        )
        .unwrap();
    w2.set_body_type(a, BodyType::Static).unwrap();
    let bob = w2
        .create_body(
            Pose::from_position(Vec3::new(0.0, 8.0, 0.0)),
            Shape::Sphere { radius: 0.3 },
        )
        .unwrap();
    w2.set_body_mass(bob, 5.0).unwrap();
    let bs = w2
        .create_ball_socket_joint(a, bob, Vec3::new(0.0, 10.0, 0.0))
        .unwrap();
    w2.set_joint_break_force(bs, 1000.0, 1e10).unwrap();
    for _ in 0..300 {
        w2.step(1.0 / 60.0);
        assert!(!w2.is_joint_broken(bs).unwrap());
    }
}

#[test]
fn prismatic_spring_conetwist_and_destroy_body_cleanup() {
    let mut world = PhysicsWorld::new();
    world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));

    let anchor = world
        .create_body(
            Pose::from_position(Vec3::new(0.0, 5.0, 0.0)),
            Shape::Box {
                half_extents: Vec3::splat(0.2),
            },
        )
        .unwrap();
    world.set_body_type(anchor, BodyType::Static).unwrap();

    let slider = world
        .create_body(
            Pose::from_position(Vec3::new(0.0, 7.0, 0.0)),
            Shape::Box {
                half_extents: Vec3::splat(0.3),
            },
        )
        .unwrap();
    let prism = world
        .create_prismatic_joint(anchor, slider, Vec3::new(0.0, 2.0, 0.0), Vec3::ZERO, Vec3::X)
        .unwrap();
    if let JointKind::Prismatic {
        enable_limits,
        lower_limit,
        upper_limit,
        enable_motor,
        motor_speed,
        max_motor_force,
        ..
    } = &mut world.joint_mut(prism).unwrap().kind
    {
        *enable_limits = true;
        *lower_limit = -1.0;
        *upper_limit = 1.0;
        *enable_motor = true;
        *motor_speed = 2.0;
        *max_motor_force = 50.0;
    }

    let spring_bob = world
        .create_body(
            Pose::from_position(Vec3::new(5.0, 3.0, 0.0)),
            Shape::Sphere { radius: 0.3 },
        )
        .unwrap();
    let spring = world
        .create_spring_joint(anchor, spring_bob, Vec3::new(5.0, 0.0, 0.0), Vec3::ZERO, 2.0, 120.0, 8.0)
        .unwrap();
    world
        .set_spring_frequency_and_damping(spring, 4.0, 0.5, 1.0)
        .unwrap();

    let pend = world
        .create_body(
            Pose::from_position(Vec3::new(-5.0, 3.0, 0.0)),
            Shape::Capsule {
                radius: 0.2,
                height: 1.0,
            },
        )
        .unwrap();
    let _cone = world
        .create_cone_twist_joint(
            anchor,
            pend,
            Vec3::new(-5.0, 0.0, 0.0),
            Vec3::new(0.0, 2.0, 0.0),
            Vec3::NEG_Y,
            Vec3::NEG_Y,
            0.5,
            -0.3,
            0.3,
        )
        .unwrap();

    for _ in 0..60 {
        world.step(1.0 / 60.0);
    }
    let slider_pos = world.body_position(slider).unwrap();
    assert!(slider_pos.x > 0.2 && slider_pos.x <= 1.2);
    assert!(slider_pos.y > 6.5);

    // Destroying anchor automatically removes all 3 attached joints cleanly.
    assert_eq!(world.joint_count(), 3);
    world.destroy_body(anchor).unwrap();
    assert_eq!(world.joint_count(), 0);
    assert_eq!(world.joint(prism), Err(PhysicsError::JointNotFound));
}
