use baryon_collision::{HeightfieldData, Shape, StaticMeshData};
use baryon_core::{BodyType, Pose};
use baryon_dynamics::{BodyDesc, PhysicsWorld};
use glam::{Quat, Vec3};
use std::sync::Arc;

fn add_floor(world: &mut PhysicsWorld, restitution: f32, friction: f32) {
    world
        .create_body_desc(BodyDesc {
            pose: Pose::from_position(Vec3::new(0.0, -0.5, 0.0)),
            shape: Shape::Box {
                half_extents: Vec3::new(30.0, 0.5, 30.0),
            },
            body_type: BodyType::Static,
            friction,
            restitution,
            ..Default::default()
        })
        .unwrap();
}

#[test]
fn restitution_apex_follows_e_squared_law_with_zero_damping() {
    for (e, expected_ratio) in [(0.0_f32, 0.0_f32), (0.5, 0.25), (0.8, 0.64), (1.0, 1.0)] {
        let mut world = PhysicsWorld::new();
        world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
        add_floor(&mut world, e, 0.0);

        let r = 0.4_f32;
        let h0 = 5.0_f32;
        let ball = world
            .create_body_desc(BodyDesc {
                pose: Pose::from_position(Vec3::new(0.0, r + h0, 0.0)),
                shape: Shape::Sphere { radius: r },
                restitution: e,
                friction: 0.0,
                linear_damping: 0.0,
                angular_damping: 0.0,
                use_ccd: false,
                ..Default::default()
            })
            .unwrap();

        let mut hit_floor = false;
        let mut max_rebound_h = 0.0_f32;
        for _ in 0..240 {
            world.step(1.0 / 60.0);
            let y = world.body_position(ball).unwrap().y;
            let vy = world.body_linear_velocity(ball).unwrap().y;
            if vy > 0.2 {
                hit_floor = true;
            }
            if hit_floor {
                max_rebound_h = max_rebound_h.max(y - r);
            }
        }
        let actual_ratio = max_rebound_h / h0;
        assert!(
            (actual_ratio - expected_ratio).abs() < 0.06,
            "e={e}: expected apex ratio {expected_ratio}, got {actual_ratio}"
        );
    }
}

#[test]
fn coulomb_inclined_plane_static_and_sliding_accuracy() {
    let theta = 20.0_f32.to_radians(); // tan(20 deg) = 0.36397
    let g = 9.81_f32;
    let ramp_rot = Quat::from_rotation_z(-theta);
    let ramp_normal = ramp_rot * Vec3::Y;
    let down_slope = ramp_rot * Vec3::X; // tilted downward toward +X

    // Case A: mu = 0.50 > tan(20 deg) => must hold static without sliding (< 2 mm).
    {
        let mut world = PhysicsWorld::new();
        world.set_acceleration_field(Vec3::new(0.0, -g, 0.0));
        let mut s = world.settings().clone();
        s.enable_sleeping = false;
        world.set_settings(s);

        world
            .create_body_desc(BodyDesc {
                pose: Pose::new(Vec3::ZERO, ramp_rot),
                shape: Shape::Box {
                    half_extents: Vec3::new(10.0, 0.5, 4.0),
                },
                body_type: BodyType::Static,
                friction: 0.50,
                ..Default::default()
            })
            .unwrap();

        let start_pos = ramp_normal * 1.0; // box half_height=0.5 resting on top face y_local=0.5
        let box_h = world
            .create_body_desc(BodyDesc {
                pose: Pose::new(start_pos, ramp_rot),
                shape: Shape::Box {
                    half_extents: Vec3::splat(0.5),
                },
                friction: 0.50,
                linear_damping: 0.0,
                angular_damping: 0.0,
                ..Default::default()
            })
            .unwrap();

        for _ in 0..120 {
            world.step(1.0 / 60.0);
        }
        let drift = (world.body_position(box_h).unwrap() - start_pos).dot(down_slope);
        assert!(
            drift.abs() < 0.004,
            "high friction (mu=0.50 > tan20=0.364) should prevent sliding, drift={drift}"
        );
    }

    // Case B: mu = 0.20 < tan(20 deg) => must accelerate at a = g*(sin(theta) - mu*cos(theta)).
    {
        let mut world = PhysicsWorld::new();
        world.set_acceleration_field(Vec3::new(0.0, -g, 0.0));
        let mut s = world.settings().clone();
        s.enable_sleeping = false;
        world.set_settings(s);

        world
            .create_body_desc(BodyDesc {
                pose: Pose::new(Vec3::ZERO, ramp_rot),
                shape: Shape::Box {
                    half_extents: Vec3::new(20.0, 0.5, 4.0),
                },
                body_type: BodyType::Static,
                friction: 0.20,
                ..Default::default()
            })
            .unwrap();

        let start_pos = ramp_normal * 1.0;
        let box_h = world
            .create_body_desc(BodyDesc {
                pose: Pose::new(start_pos, ramp_rot),
                shape: Shape::Box {
                    half_extents: Vec3::splat(0.5),
                },
                friction: 0.20,
                linear_damping: 0.0,
                angular_damping: 0.0,
                ..Default::default()
            })
            .unwrap();

        for _ in 0..60 {
            world.step(1.0 / 60.0);
        }
        let v_slope = world.body_linear_velocity(box_h).unwrap().dot(down_slope);
        let expected_a = g * (theta.sin() - 0.20 * theta.cos()); // ~1.511 m/s^2
        let expected_v = expected_a * 1.0;
        let rel_err = (v_slope - expected_v).abs() / expected_v;
        assert!(
            rel_err < 0.04,
            "sliding velocity {v_slope:.4} should match Coulomb analytical {expected_v:.4} (err={rel_err:.4})"
        );
    }
}

#[test]
fn seam_free_sliding_over_mesh_and_heightfield_and_rolling_friction() {
    // 1. Multi-triangle flat mesh: 200 triangles, 0 ghost bounces.
    let mut world = PhysicsWorld::new();
    world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
    let n = 10usize;
    let cell = 2.0_f32;
    let mut verts = Vec::new();
    for z in 0..=n {
        for x in 0..=n {
            verts.push(Vec3::new((x as f32 - 5.0) * cell, 0.0, (z as f32 - 5.0) * cell));
        }
    }
    let mut indices = Vec::new();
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
            ..Default::default()
        })
        .unwrap();
    let slider = world
        .create_body_desc(BodyDesc {
            pose: Pose::from_position(Vec3::new(-7.0, 0.5, 0.0)),
            shape: Shape::Box {
                half_extents: Vec3::splat(0.5),
            },
            friction: 0.0,
            linear_damping: 0.0,
            angular_damping: 0.0,
            linear_velocity: Vec3::new(6.0, 0.0, 0.0),
            ..Default::default()
        })
        .unwrap();

    let mut max_vy = 0.0_f32;
    let mut max_w = 0.0_f32;
    for _ in 0..120 {
        world.step(1.0 / 60.0);
        max_vy = max_vy.max(world.body_linear_velocity(slider).unwrap().y.abs());
        max_w = max_w.max(world.body_angular_velocity(slider).unwrap().length());
    }
    assert!(world.body_position(slider).unwrap().x > 4.0);
    assert!(max_vy < 0.05, "max |vy|={max_vy}");
    assert!(max_w < 0.05, "max |w|={max_w}");

    // 2. Heightfield flat grid seam-free sliding.
    let mut w_hf = PhysicsWorld::new();
    w_hf.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
    let hf = Arc::new(HeightfieldData::new(11, 11, 2.0, vec![0.0; 121], true));
    w_hf.create_body_desc(BodyDesc {
        pose: Pose::IDENTITY,
        shape: Shape::Heightfield(hf),
        body_type: BodyType::Static,
        friction: 0.0,
        ..Default::default()
    })
    .unwrap();
    let hf_slider = w_hf
        .create_body_desc(BodyDesc {
            pose: Pose::from_position(Vec3::new(-7.0, 0.5, 0.0)),
            shape: Shape::Box {
                half_extents: Vec3::splat(0.5),
            },
            friction: 0.0,
            linear_damping: 0.0,
            angular_damping: 0.0,
            linear_velocity: Vec3::new(6.0, 0.0, 0.0),
            ..Default::default()
        })
        .unwrap();
    let mut max_hf_vy = 0.0_f32;
    for _ in 0..120 {
        w_hf.step(1.0 / 60.0);
        max_hf_vy = max_hf_vy.max(w_hf.body_linear_velocity(hf_slider).unwrap().y.abs());
    }
    assert!(w_hf.body_position(hf_slider).unwrap().x > 4.0);
    assert!(max_hf_vy < 0.05, "heightfield max |vy|={max_hf_vy}");

    // 3. Per-material rolling_friction: 0.0 preserves spin, >0 decelerates rolling ball.
    let mut w_roll = PhysicsWorld::new();
    w_roll.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
    add_floor(&mut w_roll, 0.0, 0.5);
    let free_ball = w_roll
        .create_body_desc(BodyDesc {
            pose: Pose::from_position(Vec3::new(0.0, 0.5, -2.0)),
            shape: Shape::Sphere { radius: 0.5 },
            friction: 0.5,
            rolling_friction: 0.0,
            linear_damping: 0.0,
            angular_damping: 0.0,
            linear_velocity: Vec3::new(4.0, 0.0, 0.0),
            angular_velocity: Vec3::new(0.0, 0.0, -8.0),
            ..Default::default()
        })
        .unwrap();
    let damped_ball = w_roll
        .create_body_desc(BodyDesc {
            pose: Pose::from_position(Vec3::new(0.0, 0.5, 2.0)),
            shape: Shape::Sphere { radius: 0.5 },
            friction: 0.5,
            rolling_friction: 0.05,
            linear_damping: 0.0,
            angular_damping: 0.0,
            linear_velocity: Vec3::new(4.0, 0.0, 0.0),
            angular_velocity: Vec3::new(0.0, 0.0, -8.0),
            ..Default::default()
        })
        .unwrap();
    for _ in 0..120 {
        w_roll.step(1.0 / 60.0);
    }
    assert!(w_roll.body_linear_velocity(free_ball).unwrap().x > 3.9);
    let expected_vx = 4.0 - (5.0 / 7.0) * (0.05 * 9.81 / 0.5) * 2.0;
    let actual_vx = w_roll.body_linear_velocity(damped_ball).unwrap().x;
    let actual_wz = w_roll.body_angular_velocity(damped_ball).unwrap().z;
    assert!(
        (actual_vx - expected_vx).abs() < 0.08,
        "rolling vx={actual_vx}, expected={expected_vx}"
    );
    assert!(
        (actual_vx + actual_wz * 0.5).abs() < 0.05,
        "rolling ball must maintain no-slip v = -wz*R: vx={actual_vx}, wz={actual_wz}"
    );
}
