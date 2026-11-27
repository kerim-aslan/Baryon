use baryon_collision::{CompoundChild, Shape};
use baryon_core::{BodyType, LockAxis, Pose};
use baryon_dynamics::{BodyDesc, PhysicsWorld};
use glam::Vec3;

#[test]
fn free_fall_and_gravity_scale_match_kinematics() {
    let mut world = PhysicsWorld::new();
    let g = -9.81_f32;
    world.set_acceleration_field(Vec3::new(0.0, g, 0.0));

    let body = world
        .create_body_desc(BodyDesc {
            pose: Pose::from_position(Vec3::new(0.0, 20.0, 0.0)),
            shape: Shape::Sphere { radius: 0.2 },
            linear_damping: 0.0,
            angular_damping: 0.0,
            ..Default::default()
        })
        .unwrap();

    let zero_g = world
        .create_body_desc(BodyDesc {
            pose: Pose::from_position(Vec3::new(3.0, 10.0, 0.0)),
            shape: Shape::Sphere { radius: 0.2 },
            gravity_scale: 0.0,
            linear_damping: 0.0,
            ..Default::default()
        })
        .unwrap();

    let inv_g = world
        .create_body_desc(BodyDesc {
            pose: Pose::from_position(Vec3::new(-3.0, 10.0, 0.0)),
            shape: Shape::Sphere { radius: 0.2 },
            gravity_scale: -0.5,
            linear_damping: 0.0,
            ..Default::default()
        })
        .unwrap();

    let dt = 1.0 / 60.0;
    let steps = 60;
    for _ in 0..steps {
        world.step(dt);
    }

    // Symplectic Euler discrete sum over N steps:
    // y_N = y_0 + dt * sum_{k=1..N} (g * k * dt) = y_0 + 0.5 * g * N*(N+1) * dt^2.
    let n = steps as f32;
    let expected_y = 20.0 + 0.5 * g * n * (n + 1.0) * dt * dt;
    let actual_y = world.body_position(body).unwrap().y;
    assert!(
        (actual_y - expected_y).abs() < 1e-4,
        "free-fall expected {expected_y}, got {actual_y}"
    );
    assert!((world.body_linear_velocity(body).unwrap().y - g * 1.0).abs() < 1e-4);

    assert!((world.body_position(zero_g).unwrap().y - 10.0).abs() < 1e-6);
    let expected_inv_y = 10.0 + 0.5 * (-0.5 * g) * n * (n + 1.0) * dt * dt;
    assert!((world.body_position(inv_g).unwrap().y - expected_inv_y).abs() < 1e-4);
}

#[test]
fn force_and_impulse_at_point_induce_exact_linear_and_angular_change() {
    let mut world = PhysicsWorld::new();
    world.set_acceleration_field(Vec3::ZERO);

    let b = world
        .create_body_desc(BodyDesc {
            pose: Pose::from_position(Vec3::ZERO),
            shape: Shape::Box {
                half_extents: Vec3::splat(0.5), // 1x1x1 unit cube, m=2 => I = 2*(1+1)/12 = 1/3
            },
            mass: 2.0,
            linear_damping: 0.0,
            angular_damping: 0.0,
            ..Default::default()
        })
        .unwrap();

    // Apply impulse J = (0, 6, 0) at r = (0.5, 0, 0) => dv = (0, 3, 0), tau_imp = (0, 0, 3), dw = (0, 0, 9).
    world
        .apply_impulse_at_point(b, Vec3::new(0.0, 6.0, 0.0), Vec3::new(0.5, 0.0, 0.0))
        .unwrap();
    let v = world.body_linear_velocity(b).unwrap();
    let w = world.body_angular_velocity(b).unwrap();
    assert!((v - Vec3::new(0.0, 3.0, 0.0)).length() < 1e-5);
    assert!((w - Vec3::new(0.0, 0.0, 9.0)).length() < 1e-4);

    // Lock2D freezes Z linear and X/Y angular velocities even under off-center forces.
    let b2 = world
        .create_body_desc(BodyDesc {
            pose: Pose::from_position(Vec3::new(5.0, 0.0, 0.0)),
            shape: Shape::Box {
                half_extents: Vec3::splat(0.5),
            },
            locked_axes: LockAxis::LOCK_2D,
            ..Default::default()
        })
        .unwrap();
    world
        .apply_impulse_at_point(b2, Vec3::new(1.0, 2.0, 5.0), Vec3::new(5.5, 0.5, 0.5))
        .unwrap();
    world.step(1.0 / 60.0);
    let v2 = world.body_linear_velocity(b2).unwrap();
    let w2 = world.body_angular_velocity(b2).unwrap();
    assert_eq!(v2.z, 0.0);
    assert_eq!(w2.x, 0.0);
    assert_eq!(w2.y, 0.0);
}

#[test]
fn rk4_gyroscopic_torque_conserves_angular_momentum_and_produces_dzhanibekov_flip() {
    let mut world = PhysicsWorld::new();
    world.set_acceleration_field(Vec3::ZERO);
    let mut s = world.settings().clone();
    s.enable_gyroscopic_torque = true;
    s.enable_sleeping = false;
    world.set_settings(s);

    // T-handle with three distinct principal moments of inertia (I1 < I2 < I3).
    let t_shape = Shape::Compound(vec![
        CompoundChild::new(
            Shape::Box {
                half_extents: Vec3::new(1.2, 0.12, 0.12),
            },
            Pose::IDENTITY,
        ),
        CompoundChild::new(
            Shape::Box {
                half_extents: Vec3::new(0.12, 0.75, 0.12),
            },
            Pose::from_position(Vec3::new(0.0, 0.75, 0.0)),
        ),
    ]);
    let _b = world
        .create_body_desc(BodyDesc {
            pose: Pose::IDENTITY,
            shape: t_shape,
            mass: 3.0,
            linear_damping: 0.0,
            angular_damping: 0.0,
            use_gyroscopic_torque: true,
            angular_velocity: Vec3::new(0.15, 14.0, 0.05),
            ..Default::default()
        })
        .unwrap();

    let record0 = world.iter_bodies().next().unwrap().1;
    let i_local = record0.mass_props.local_inertia_tensor;
    let l0 = record0.pose.orientation_matrix()
        * (i_local * (record0.pose.orientation_matrix().transpose() * record0.motion.angular_velocity));
    let l0_mag = l0.length();
    let e0 = 0.5
        * (record0.pose.orientation_matrix().transpose() * record0.motion.angular_velocity)
            .dot(i_local * (record0.pose.orientation_matrix().transpose() * record0.motion.angular_velocity));

    let mut flipped = false;
    for _ in 0..360 {
        world.step(1.0 / 60.0);
        let (_, rec) = world.iter_bodies().next().unwrap();
        let r = rec.pose.orientation_matrix();
        let w_body = r.transpose() * rec.motion.angular_velocity;
        let l_world = r * (i_local * w_body);
        let l_mag_err = (l_world.length() - l0_mag).abs() / l0_mag;
        assert!(
            l_mag_err < 1e-3,
            "angular momentum magnitude drift {l_mag_err} exceeded 0.1%"
        );
        let e = 0.5 * w_body.dot(i_local * w_body);
        assert!(
            e <= e0 + 1e-4,
            "kinetic energy must not grow under RK4 gyroscopic torque: e={e}, e0={e0}"
        );
        if (rec.pose.orientation * Vec3::Y).y < -0.5 {
            flipped = true;
        }
    }
    assert!(flipped, "intermediate-axis T-handle must exhibit Dzhanibekov flip");
    assert_eq!(BodyType::Dynamic, world.iter_bodies().next().unwrap().1.state.body_type);
}
