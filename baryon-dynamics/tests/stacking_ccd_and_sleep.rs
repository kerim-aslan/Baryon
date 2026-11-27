use baryon_collision::{Shape, StaticMeshData};
use baryon_core::{BodyHandle, BodyType, PhysicsConstants, Pose};
use baryon_dynamics::{BodyDesc, PhysicsWorld};
use glam::{Quat, Vec3};
use std::f32::consts::FRAC_PI_4;
use std::sync::Arc;

fn add_ground(world: &mut PhysicsWorld) {
    world
        .create_body_desc(BodyDesc {
            pose: Pose::from_position(Vec3::new(0.0, -0.5, 0.0)),
            shape: Shape::Box {
                half_extents: Vec3::new(30.0, 0.5, 30.0),
            },
            body_type: BodyType::Static,
            friction: 0.6,
            ..Default::default()
        })
        .unwrap();
}

#[test]
fn aligned_offset_and_20_to_1_mass_ratio_box_stacks() {
    // 1. 10-box aligned tower + 8-box offset tower + 20:1 heavy-on-light stack.
    let mut world = PhysicsWorld::new();
    world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
    add_ground(&mut world);

    let mut aligned = Vec::new();
    for i in 0..10 {
        aligned.push(
            world
                .create_body_desc(BodyDesc {
                    pose: Pose::from_position(Vec3::new(-4.0, 0.5 + i as f32, 0.0)),
                    shape: Shape::Box {
                        half_extents: Vec3::splat(0.5),
                    },
                    friction: 0.6,
                    ..Default::default()
                })
                .unwrap(),
        );
    }

    let mut offset = Vec::new();
    for i in 0..8 {
        let x_off = if i % 2 == 0 { 0.0 } else { 0.18 };
        offset.push(
            world
                .create_body_desc(BodyDesc {
                    pose: Pose::from_position(Vec3::new(x_off, 0.5 + i as f32, 0.0)),
                    shape: Shape::Box {
                        half_extents: Vec3::splat(0.5),
                    },
                    friction: 0.6,
                    ..Default::default()
                })
                .unwrap(),
        );
    }

    // 20:1 heavy-on-light stack: 20 kg box on top of 1 kg box.
    let light = world
        .create_body_desc(BodyDesc {
            pose: Pose::from_position(Vec3::new(4.0, 0.5, 0.0)),
            shape: Shape::Box {
                half_extents: Vec3::splat(0.5),
            },
            mass: 1.0,
            friction: 0.6,
            ..Default::default()
        })
        .unwrap();
    let heavy = world
        .create_body_desc(BodyDesc {
            pose: Pose::from_position(Vec3::new(4.0, 1.5, 0.0)),
            shape: Shape::Box {
                half_extents: Vec3::splat(0.5),
            },
            mass: 20.0,
            friction: 0.6,
            ..Default::default()
        })
        .unwrap();

    for _ in 0..240 {
        world.step(1.0 / 60.0);
    }

    assert!((world.body_position(aligned[9]).unwrap().y - 9.5).abs() < 0.08);
    assert!((world.body_position(offset[7]).unwrap().y - 7.5).abs() < 0.08);
    assert!((world.body_position(light).unwrap().y - 0.5).abs() < 0.02);
    assert!((world.body_position(heavy).unwrap().y - 1.5).abs() < 0.03);
}

#[test]
fn resting_primitives_penetration_within_slop_and_whole_island_sleep() {
    let mut world = PhysicsWorld::new();
    world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
    add_ground(&mut world);

    // 18 boxes in a load-bearing 6-5-4-3 brick pyramid (> 16 bodies, testing NO partial-island sleep hack).
    let mut stack: Vec<BodyHandle> = Vec::new();
    let spacing = 1.04_f32;
    for row in 0..4 {
        let count = 6 - row;
        let x_start = -0.5 * (count as f32 - 1.0) * spacing;
        for c in 0..count {
            let x = x_start + c as f32 * spacing;
            stack.push(
                world
                    .create_body_desc(BodyDesc {
                        pose: Pose::from_position(Vec3::new(x, 0.5 + row as f32, 0.0)),
                        shape: Shape::Box {
                            half_extents: Vec3::splat(0.5),
                        },
                        friction: 0.6,
                        ..Default::default()
                    })
                    .unwrap(),
            );
        }
    }

    let cyl = world
        .create_body_desc(BodyDesc {
            pose: Pose::from_position(Vec3::new(6.0, 0.6, 0.0)),
            shape: Shape::Cylinder {
                radius: 0.45,
                half_height: 0.5,
            },
            friction: 0.5,
            ..Default::default()
        })
        .unwrap();
    let cone = world
        .create_body_desc(BodyDesc {
            pose: Pose::from_position(Vec3::new(8.0, 0.5, 0.0)),
            shape: Shape::Cone {
                radius: 0.5,
                height: 1.2, // cone_base_y = -0.3 => rest center y = 0.3
            },
            friction: 0.5,
            ..Default::default()
        })
        .unwrap();

    for _ in 0..240 {
        world.step(1.0 / 60.0);
    }

    // Whole island sleep consistency: all bodies in stack should sleep together within 4s.
    let sleeping_count = stack
        .iter()
        .filter(|&&h| world.is_body_sleeping(h).unwrap())
        .count();
    assert_eq!(sleeping_count, stack.len(), "entire island must sleep cleanly");
    assert!(world.is_body_sleeping(cyl).unwrap());
    assert!(world.is_body_sleeping(cone).unwrap());

    // Verify NGS keeps resting penetration <= LINEAR_SLOP + 2mm.
    for m in world.manifolds().values() {
        assert!(
            m.penetration <= PhysicsConstants::LINEAR_SLOP + 0.005,
            "resting penetration {} exceeded slop+margin",
            m.penetration
        );
    }
    assert!((world.body_position(cyl).unwrap().y - 0.5).abs() < 0.015);
    assert!((world.body_position(cone).unwrap().y - 0.3).abs() < 0.015);

    // Wake by destroying a middle bottom brick (`stack[2]`) under rows 1-3.
    world.destroy_body(stack[2]).unwrap();
    assert!(!world.is_body_sleeping(stack[7]).unwrap());
    assert!(!world.is_body_sleeping(stack[12]).unwrap());
}

#[test]
fn ccd_200mps_thin_rotated_and_mesh_walls_never_tunnel() {
    let mut world = PhysicsWorld::new();
    world.set_acceleration_field(Vec3::ZERO);

    // Thin vertical wall at x=4.
    world
        .create_body_desc(BodyDesc {
            pose: Pose::from_position(Vec3::new(4.0, 0.0, 0.0)),
            shape: Shape::Box {
                half_extents: Vec3::new(0.02, 3.0, 3.0),
            },
            body_type: BodyType::Static,
            ..Default::default()
        })
        .unwrap();
    let bullet = world
        .create_body_desc(BodyDesc {
            pose: Pose::from_position(Vec3::new(-4.0, 0.0, 0.0)),
            shape: Shape::Sphere { radius: 0.15 },
            linear_velocity: Vec3::new(200.0, 0.0, 0.0),
            use_ccd: true,
            ..Default::default()
        })
        .unwrap();

    // Rotated 45-degree wall at x=4, z=10 (wide enough to contain deflected slide across 15 steps).
    let wall_pos = Vec3::new(4.0, 0.0, 10.0);
    let wall_rot = Quat::from_rotation_y(FRAC_PI_4);
    let wall_front_normal = wall_rot * Vec3::NEG_X;
    world
        .create_body_desc(BodyDesc {
            pose: Pose::new(wall_pos, wall_rot),
            shape: Shape::Box {
                half_extents: Vec3::new(0.02, 5.0, 15.0),
            },
            body_type: BodyType::Static,
            ..Default::default()
        })
        .unwrap();
    let box_bullet = world
        .create_body_desc(BodyDesc {
            pose: Pose::from_position(Vec3::new(-4.0, 0.0, 10.0)),
            shape: Shape::Box {
                half_extents: Vec3::splat(0.2),
            },
            linear_velocity: Vec3::new(150.0, 0.0, 0.0),
            use_ccd: true,
            ..Default::default()
        })
        .unwrap();

    // StaticMesh floor at y=0, z=-10.
    let mesh = Arc::new(
        StaticMeshData::new(
            &[
                Vec3::new(-5.0, 0.0, -15.0),
                Vec3::new(5.0, 0.0, -15.0),
                Vec3::new(5.0, 0.0, -5.0),
                Vec3::new(-5.0, 0.0, -5.0),
            ],
            &[0, 2, 1, 0, 3, 2],
        )
        .unwrap(),
    );
    world
        .create_body_desc(BodyDesc {
            pose: Pose::IDENTITY,
            shape: Shape::StaticMesh(mesh),
            body_type: BodyType::Static,
            ..Default::default()
        })
        .unwrap();
    let drop_bullet = world
        .create_body_desc(BodyDesc {
            pose: Pose::from_position(Vec3::new(0.0, 6.0, -10.0)),
            shape: Shape::Sphere { radius: 0.15 },
            linear_velocity: Vec3::new(0.0, -180.0, 0.0),
            use_ccd: true,
            ..Default::default()
        })
        .unwrap();

    for _ in 0..15 {
        world.step(1.0 / 60.0);
        assert!(world.body_position(bullet).unwrap().x <= 4.02);
        let box_signed_dist =
            (world.body_position(box_bullet).unwrap() - wall_pos).dot(wall_front_normal);
        assert!(
            box_signed_dist >= -0.03,
            "45-deg thin wall tunneling: signed_dist={box_signed_dist}"
        );
        assert!(world.body_position(drop_bullet).unwrap().y >= -0.02);
    }
}

#[test]
fn large_dense_box_pile_settles_without_center_jitter() {
    let mut world = PhysicsWorld::new();
    world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
    add_ground(&mut world);

    // 5x5x5 = 125 dense unit boxes (> 16 bodies) with slight spacing/drop so contacts collide and settle.
    let mut pile = Vec::with_capacity(125);
    let spacing = 1.02_f32;
    for y in 0..5 {
        for z in 0..5 {
            for x in 0..5 {
                let px = (x as f32 - 2.0) * spacing;
                let pz = (z as f32 - 2.0) * spacing;
                let py = 0.505 + (y as f32) * 1.005;
                let idx = y * 25 + z * 5 + x;
                let lin_vel = if idx == 124 {
                    Vec3::new(0.15, 0.0, 0.0)
                } else {
                    Vec3::ZERO
                };
                pile.push(
                    world
                        .create_body_desc(BodyDesc {
                            pose: Pose::from_position(Vec3::new(px, py, pz)),
                            shape: Shape::Box {
                                half_extents: Vec3::splat(0.5),
                            },
                            friction: 0.6,
                            linear_velocity: lin_vel,
                            ..Default::default()
                        })
                        .unwrap(),
                );
            }
        }
    }

    for _ in 0..300 {
        world.step(1.0 / 60.0);
    }

    let mut settled_count = 0usize;
    let mut sleeping_count = 0usize;
    for (idx, &h) in pile.iter().enumerate() {
        let sleeping = world.is_body_sleeping(h).unwrap();
        let speed = world.body_linear_velocity(h).unwrap().length();
        let ang_speed = world.body_angular_velocity(h).unwrap().length();
        if sleeping {
            sleeping_count += 1;
        }
        if sleeping || (speed < 0.02 && ang_speed < 0.02) {
            settled_count += 1;
        }
        // Bottom/center layers (y = 0..3) must settle cleanly without center jitter.
        if idx < 75 {
            assert!(
                sleeping || (speed < 0.02 && ang_speed < 0.02),
                "center/bottom box {idx} jittering: sleeping={sleeping}, v={speed:.4}, w={ang_speed:.4}"
            );
        }
    }

    assert!(
        settled_count >= (pile.len() * 4) / 5,
        "at least 80% of 125-box pile must settle, settled={settled_count}/{}, sleeping={sleeping_count}",
        pile.len()
    );
    assert!(
        sleeping_count >= (pile.len() * 4) / 5,
        "grounded bottom-up sleep must put >=80% of settled pile to sleep, sleeping={sleeping_count}/{}",
        pile.len()
    );

    // Destroying bottom center box (y=0, z=2, x=2 => index 12) must wake the box above it (index 37).
    world.destroy_body(pile[12]).unwrap();
    assert!(!world.is_body_sleeping(pile[37]).unwrap());
}

#[test]
fn ccd_850mps_supersonic_never_tunnels() {
    let mut world = PhysicsWorld::new();
    world.set_acceleration_field(Vec3::ZERO);

    // 4 cm thin static wall at x=4
    world
        .create_body_desc(BodyDesc {
            pose: Pose::from_position(Vec3::new(4.0, 0.0, 0.0)),
            shape: Shape::Box {
                half_extents: Vec3::new(0.02, 3.0, 3.0),
            },
            body_type: BodyType::Static,
            ..Default::default()
        })
        .unwrap();
    let bullet = world
        .create_body_desc(BodyDesc {
            pose: Pose::from_position(Vec3::new(-8.0, 0.0, 0.0)),
            shape: Shape::Sphere { radius: 0.2 },
            linear_velocity: Vec3::new(850.0, 0.0, 0.0),
            restitution: 0.8,
            use_ccd: true,
            ..Default::default()
        })
        .unwrap();

    // 45-deg thin wall at x=4, z=10
    let wall_pos = Vec3::new(4.0, 0.0, 10.0);
    let wall_rot = Quat::from_rotation_y(FRAC_PI_4);
    let wall_front_normal = wall_rot * Vec3::NEG_X;
    world
        .create_body_desc(BodyDesc {
            pose: Pose::new(wall_pos, wall_rot),
            shape: Shape::Box {
                half_extents: Vec3::new(0.02, 5.0, 15.0),
            },
            body_type: BodyType::Static,
            ..Default::default()
        })
        .unwrap();
    let box_bullet = world
        .create_body_desc(BodyDesc {
            pose: Pose::from_position(Vec3::new(-8.0, 0.0, 10.0)),
            shape: Shape::Box {
                half_extents: Vec3::splat(0.25),
            },
            linear_velocity: Vec3::new(850.0, 0.0, 0.0),
            restitution: 0.5,
            use_ccd: true,
            ..Default::default()
        })
        .unwrap();

    for step in 0..10 {
        world.step(1.0 / 60.0);
        let bx = world.body_position(bullet).unwrap().x;
        assert!(bx <= 4.02, "step {step}: 850 m/s sphere tunneled to x={bx}");
        let box_signed_dist =
            (world.body_position(box_bullet).unwrap() - wall_pos).dot(wall_front_normal);
        assert!(
            box_signed_dist >= -0.03,
            "step {step}: 850 m/s box tunneled 45-deg wall, signed_dist={box_signed_dist}"
        );
    }
}
