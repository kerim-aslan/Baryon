use baryon_collision::Shape;
use baryon_core::{BodyType, Pose};
use baryon_dynamics::{BodyDesc, PhysicsWorld};
use glam::Vec3;
use std::f32::consts::PI;

#[test]
fn distance_pendulum_period_and_length_conservation() {
    let mut world = PhysicsWorld::new();
    let g = 9.81_f32;
    world.set_acceleration_field(Vec3::new(0.0, -g, 0.0));
    let mut s = world.settings().clone();
    s.enable_sleeping = false;
    world.set_settings(s);

    let l = 2.0_f32;
    let pivot = world
        .create_body_desc(BodyDesc {
            pose: Pose::from_position(Vec3::new(0.0, 5.0, 0.0)),
            shape: Shape::Sphere { radius: 0.1 },
            body_type: BodyType::Static,
            ..Default::default()
        })
        .unwrap();

    // Small initial angle (10 degrees) so simple-pendulum period T = 2*pi*sqrt(L/g) holds!
    let theta0 = 10.0_f32.to_radians();
    let bob_pos = Vec3::new(l * theta0.sin(), 5.0 - l * theta0.cos(), 0.0);
    let bob = world
        .create_body_desc(BodyDesc {
            pose: Pose::from_position(bob_pos),
            shape: Shape::Sphere { radius: 0.1 },
            mass: 2.0,
            linear_damping: 0.0,
            angular_damping: 0.0,
            ..Default::default()
        })
        .unwrap();

    let jh = world.create_distance_joint(pivot, bob, l).unwrap();
    world.set_joint_collide_connected(jh, false).unwrap();

    let mut max_len_err = 0.0_f32;
    let mut prev_x = bob_pos.x;
    let mut crossings = Vec::new();
    let dt = 1.0 / 120.0;
    for step in 1..=720 {
        world.step(dt);
        let p = world.body_position(bob).unwrap();
        let dist = (p - Vec3::new(0.0, 5.0, 0.0)).length();
        max_len_err = max_len_err.max((dist - l).abs());
        if prev_x > 0.0 && p.x <= 0.0 {
            let frac = prev_x / (prev_x - p.x);
            crossings.push(((step - 1) as f32 + frac) * dt);
        }
        prev_x = p.x;
    }

    assert!(
        max_len_err < 5e-4,
        "distance pendulum length drift {max_len_err} exceeded 0.5 mm"
    );
    assert!(crossings.len() >= 2, "pendulum must complete >= 1 full period");
    let measured_t = crossings[1] - crossings[0];
    let theoretical_t = 2.0 * PI * (l / g).sqrt(); // 2.8369 s
    let rel_err = (measured_t - theoretical_t).abs() / theoretical_t;
    assert!(
        rel_err < 0.02,
        "pendulum period {measured_t:.4}s vs theoretical {theoretical_t:.4}s (err={rel_err:.4})"
    );
}

#[test]
fn heavy_ball_socket_chain_50_to_1_has_submillimeter_separation() {
    let mut world = PhysicsWorld::new();
    world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
    let mut s = world.settings().clone();
    s.enable_sleeping = false;
    world.set_settings(s);

    let anchor = world
        .create_body_desc(BodyDesc {
            pose: Pose::from_position(Vec3::new(0.0, 12.0, 0.0)),
            shape: Shape::Box {
                half_extents: Vec3::splat(0.25),
            },
            body_type: BodyType::Static,
            ..Default::default()
        })
        .unwrap();

    let mut joints = Vec::new();
    let mut prev = anchor;
    for i in 1..=6 {
        let is_last = i == 6;
        let shape = if is_last {
            Shape::Sphere { radius: 0.65 }
        } else {
            Shape::Box {
                half_extents: Vec3::new(0.45, 0.15, 0.15),
            }
        };
        let x_pos = if is_last { i as f32 + 0.15 } else { i as f32 };
        let link = world
            .create_body_desc(BodyDesc {
                pose: Pose::from_position(Vec3::new(x_pos, 12.0, 0.0)),
                shape,
                mass: if is_last { 50.0 } else { 1.0 },
                ..Default::default()
            })
            .unwrap();
        let pivot = Vec3::new(i as f32 - 0.5, 12.0, 0.0);
        let jh = world.create_ball_socket_joint(prev, link, pivot).unwrap();
        world.set_joint_collide_connected(jh, false).unwrap();
        joints.push(jh);
        prev = link;
    }

    let mut max_sep = 0.0_f32;
    for _ in 0..300 {
        world.step(1.0 / 60.0);
        for &jh in &joints {
            let j = world.joint(jh).unwrap();
            let pa = world.body_pose(j.common.body_a).unwrap();
            let pb = world.body_pose(j.common.body_b).unwrap();
            let wa = pa.transform_point(j.common.local_anchor_a);
            let wb = pb.transform_point(j.common.local_anchor_b);
            max_sep = max_sep.max((wa - wb).length());
        }
    }

    assert!(
        max_sep < 0.001,
        "50:1 BallSocket chain max anchor separation {max_sep:.6} m must stay < 1.0 mm"
    );
}

#[test]
fn fixed_cantilever_accuracy_reaction_force_and_breakage() {
    let mut world = PhysicsWorld::new();
    let g = 9.81_f32;
    world.set_acceleration_field(Vec3::new(0.0, -g, 0.0));
    let mut s = world.settings().clone();
    s.enable_sleeping = false;
    world.set_settings(s);

    let anchor = world
        .create_body_desc(BodyDesc {
            pose: Pose::from_position(Vec3::new(0.0, 6.0, 0.0)),
            shape: Shape::Box {
                half_extents: Vec3::splat(0.3),
            },
            body_type: BodyType::Static,
            ..Default::default()
        })
        .unwrap();
    let beam = world
        .create_body_desc(BodyDesc {
            pose: Pose::from_position(Vec3::new(1.5, 6.0, 0.0)),
            shape: Shape::Box {
                half_extents: Vec3::new(1.0, 0.2, 0.2),
            },
            mass: 15.0,
            ..Default::default()
        })
        .unwrap();
    let jh = world.create_fixed_joint(anchor, beam).unwrap();
    world.set_joint_collide_connected(jh, false).unwrap();
    world.set_joint_break_force(jh, 300.0, 1e10).unwrap();

    for _ in 0..60 {
        world.step(1.0 / 60.0);
        assert!(!world.is_joint_broken(jh).unwrap(), "beam must support its own weight");
    }

    let j = world.joint(jh).unwrap();
    let pa = world.body_pose(anchor).unwrap();
    let pb = world.body_pose(beam).unwrap();
    let anchor_err = (pa.transform_point(j.common.local_anchor_a) - pb.transform_point(j.common.local_anchor_b)).length();
    let angle_err = pb.orientation.angle_between(glam::Quat::IDENTITY);
    let rf = j.common.reaction_force(1.0 / 60.0);
    let expected_weight = 15.0 * g; // 147.15 N
    let rf_err = (rf - expected_weight).abs() / expected_weight;
    assert!(anchor_err < 0.001, "fixed anchor sag {anchor_err}");
    assert!(angle_err < 0.003, "fixed angular sag {angle_err}");
    assert!(rf_err < 0.05, "reaction force {rf} vs weight {expected_weight}");

    // Drop a heavy 25 kg sphere onto tip -> must snap the joint and emit event.
    let drop_ball = world
        .create_body_desc(BodyDesc {
            pose: Pose::from_position(Vec3::new(2.2, 7.5, 0.0)),
            shape: Shape::Sphere { radius: 0.4 },
            mass: 25.0,
            ..Default::default()
        })
        .unwrap();
    let _ = drop_ball;
    let mut broke = false;
    for _ in 0..90 {
        world.step(1.0 / 60.0);
        if !world.last_joint_break_events().is_empty() {
            broke = true;
            break;
        }
    }
    assert!(broke && world.is_joint_broken(jh).unwrap());
}

#[test]
fn revolute_hinge_tilt_limits_motor_and_prismatic_cantilever() {
    let mut world = PhysicsWorld::new();
    world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
    let mut s = world.settings().clone();
    s.enable_sleeping = false;
    world.set_settings(s);

    // 1. Revolute hinge around Z axis with a perpendicular gravity/lateral load.
    let rev_base = world
        .create_body_desc(BodyDesc {
            pose: Pose::from_position(Vec3::new(-4.0, 5.0, 0.0)),
            shape: Shape::Box {
                half_extents: Vec3::splat(0.25),
            },
            body_type: BodyType::Static,
            ..Default::default()
        })
        .unwrap();
    let rev_arm = world
        .create_body_desc(BodyDesc {
            pose: Pose::from_position(Vec3::new(-2.5, 5.0, 0.0)),
            shape: Shape::Box {
                half_extents: Vec3::new(1.0, 0.15, 0.15),
            },
            mass: 2.0,
            linear_damping: 0.0,
            angular_damping: 0.0,
            ..Default::default()
        })
        .unwrap();
    let j_rev = world
        .create_revolute_joint(
            rev_base,
            rev_arm,
            Vec3::ZERO,
            Vec3::new(-1.5, 0.0, 0.0),
            Vec3::Z,
            Vec3::Z,
        )
        .unwrap();
    world.set_joint_collide_connected(j_rev, false).unwrap();
    world.set_revolute_motor(j_rev, true, 3.0, 100.0).unwrap();
    world.set_revolute_limits(j_rev, true, -0.5, 0.8).unwrap();

    // 2. Prismatic slider extended to s = 1.5 m along X under gravity (tests r_a_eff = pb - pos_a).
    let rail = world
        .create_body_desc(BodyDesc {
            pose: Pose::from_position(Vec3::new(4.0, 5.0, 0.0)),
            shape: Shape::Box {
                half_extents: Vec3::new(2.0, 0.15, 0.15),
            },
            body_type: BodyType::Static,
            ..Default::default()
        })
        .unwrap();
    let slider = world
        .create_body_desc(BodyDesc {
            pose: Pose::from_position(Vec3::new(5.5, 6.2, 0.0)),
            shape: Shape::Box {
                half_extents: Vec3::splat(0.35),
            },
            mass: 4.0,
            ..Default::default()
        })
        .unwrap();
    let j_pris = world
        .create_prismatic_joint(rail, slider, Vec3::new(0.0, 1.2, 0.0), Vec3::ZERO, Vec3::X)
        .unwrap();
    world.set_joint_collide_connected(j_pris, false).unwrap();
    world.set_prismatic_limits(j_pris, true, -1.6, 1.6).unwrap();
    world.set_prismatic_motor(j_pris, true, 1.5, 60.0).unwrap();

    // Apply off-axis torque along X to rev_arm to verify hinge-tilt alignment!
    for _ in 0..90 {
        world.apply_torque(rev_arm, Vec3::new(5.0, 0.0, 0.0)).unwrap();
        world.step(1.0 / 60.0);
    }

    let arm_pose = world.body_pose(rev_arm).unwrap();
    let arm_axis = arm_pose.orientation * Vec3::Z;
    let tilt_err = arm_axis.cross(Vec3::Z).length();
    assert!(
        tilt_err < 0.005,
        "revolute hinge axis must resist perpendicular tilt: err={tilt_err}"
    );
    // Angle should clamp near upper limit 0.8 rad.
    let arm_dir = arm_pose.orientation * Vec3::X;
    let angle = arm_dir.y.atan2(arm_dir.x);
    assert!(
        (0.70..=0.83).contains(&angle),
        "revolute limit should stop near 0.8 rad, got {angle}"
    );

    let slider_pose = world.body_pose(slider).unwrap();
    let off_axis_sag = (slider_pose.position.y - 6.2).abs() + slider_pose.position.z.abs();
    let slider_rot_err = slider_pose.orientation.angle_between(glam::Quat::IDENTITY);
    assert!(off_axis_sag < 0.002, "prismatic off-axis sag {off_axis_sag}");
    assert!(slider_rot_err < 0.003, "prismatic twist {slider_rot_err}");
    assert!(slider_pose.position.x <= 5.65, "prismatic upper limit exceeded: {}", slider_pose.position.x);
}

#[test]
fn spring_equilibrium_and_conetwist_limits_and_cleanup() {
    let mut world = PhysicsWorld::new();
    let g = 9.81_f32;
    world.set_acceleration_field(Vec3::new(0.0, -g, 0.0));
    let mut s = world.settings().clone();
    s.enable_sleeping = false;
    world.set_settings(s);

    // 1. Hooke spring: m=2 kg, k=100 N/m, c=12 Ns/m, rest_length=2.0 m => eq = 2 + 2*9.81/100 = 2.1962 m.
    let top = world
        .create_body_desc(BodyDesc {
            pose: Pose::from_position(Vec3::new(-3.0, 10.0, 0.0)),
            shape: Shape::Box {
                half_extents: Vec3::splat(0.2),
            },
            body_type: BodyType::Static,
            ..Default::default()
        })
        .unwrap();
    let bob = world
        .create_body_desc(BodyDesc {
            pose: Pose::from_position(Vec3::new(-3.0, 8.0, 0.0)),
            shape: Shape::Sphere { radius: 0.3 },
            mass: 2.0,
            linear_damping: 0.0,
            ..Default::default()
        })
        .unwrap();
    let j_sp = world
        .create_spring_joint(top, bob, Vec3::ZERO, Vec3::ZERO, 2.0, 100.0, 12.0)
        .unwrap();
    world.set_joint_collide_connected(j_sp, false).unwrap();

    // 2. ConeTwist pendulum with swing limit 0.5 rad and twist limits [-0.3, 0.3] rad.
    let ct_top = world
        .create_body_desc(BodyDesc {
            pose: Pose::from_position(Vec3::new(3.0, 10.0, 0.0)),
            shape: Shape::Box {
                half_extents: Vec3::splat(0.2),
            },
            body_type: BodyType::Static,
            ..Default::default()
        })
        .unwrap();
    let ct_pend = world
        .create_body_desc(BodyDesc {
            pose: Pose::from_position(Vec3::new(3.0, 8.0, 0.0)),
            shape: Shape::Capsule {
                radius: 0.2,
                height: 1.0,
            },
            mass: 2.0,
            linear_velocity: Vec3::new(6.0, 0.0, 0.0),
            angular_velocity: Vec3::new(0.0, 6.0, 0.0),
            ..Default::default()
        })
        .unwrap();
    let j_ct = world
        .create_cone_twist_joint(
            ct_top,
            ct_pend,
            Vec3::ZERO,
            Vec3::new(0.0, 2.0, 0.0),
            Vec3::NEG_Y,
            Vec3::NEG_Y,
            0.5,
            -0.3,
            0.3,
        )
        .unwrap();
    world.set_joint_collide_connected(j_ct, false).unwrap();

    let mut max_swing = 0.0_f32;
    for _ in 0..360 {
        world.step(1.0 / 60.0);
        let q_p = world.body_orientation(ct_pend).unwrap();
        let u_a = Vec3::NEG_Y;
        let u_b = q_p * Vec3::NEG_Y;
        max_swing = max_swing.max(u_a.dot(u_b).clamp(-1.0, 1.0).acos());
    }

    let eq_len = 10.0 - world.body_position(bob).unwrap().y;
    let expected_eq = 2.0 + (2.0 * g) / 100.0;
    assert!(
        (eq_len - expected_eq).abs() / expected_eq < 0.015,
        "spring eq length {eq_len:.4} vs Hooke {expected_eq:.4}"
    );
    assert!(
        max_swing <= 0.52,
        "cone-twist swing limit 0.5 exceeded: {max_swing}"
    );

    // Destroy body cleans up attached joints in O(deg) and wakes partner.
    world.destroy_body(bob).unwrap();
    assert_eq!(world.joint_count(), 1);
    assert!(world.joint(j_sp).is_err());
}
