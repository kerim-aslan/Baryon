use baryon_collision::Shape;
use baryon_core::{BodyType, PhysicsConstants, Pose};
use baryon_dynamics::{BodyDesc, PhysicsWorld};
use glam::{Quat, Vec3};
use std::f32::consts::FRAC_PI_4;

fn add_ground(world: &mut PhysicsWorld, half_w: f32) {
    world
        .create_body_desc(BodyDesc {
            pose: Pose::from_position(Vec3::new(0.0, -0.5, 0.0)),
            shape: Shape::Box {
                half_extents: Vec3::new(half_w, 0.5, half_w),
            },
            body_type: BodyType::Static,
            friction: 0.6,
            ..Default::default()
        })
        .unwrap();
}

fn measure_world(world: &PhysicsWorld) -> (f32, f32, usize, bool) {
    let mut max_pen = 0.0_f32;
    for m in world.manifolds().values() {
        max_pen = max_pen.max(m.penetration);
    }
    let mut max_v = 0.0_f32;
    let mut awake = 0usize;
    let mut all_finite = true;
    for (_, rec) in world.iter_bodies() {
        if !rec.pose.position.is_finite()
            || !rec.pose.orientation.is_finite()
            || !rec.motion.linear_velocity.is_finite()
            || !rec.motion.angular_velocity.is_finite()
        {
            all_finite = false;
        }
        if rec.state.body_type == BodyType::Dynamic {
            if !rec.state.is_sleeping {
                awake += 1;
            }
            max_v = max_v.max(rec.motion.linear_velocity.length());
        }
    }
    (max_pen, max_v, awake, all_finite)
}

#[test]
fn chain_compression_sleep_off_vs_sleep_on() {
    for enable_sleep in [false, true] {
        let mut world = PhysicsWorld::new();
        let mut s = world.settings().clone();
        s.enable_sleeping = enable_sleep;
        world.set_settings(s);
        world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
        add_ground(&mut world, 30.0);

        // 10 boxes lined up along X with 1cm gaps
        for i in 0..10 {
            let x = (i as f32 - 4.5) * 1.01;
            world
                .create_body_desc(BodyDesc {
                    pose: Pose::from_position(Vec3::new(x, 0.5, 0.0)),
                    shape: Shape::Box {
                        half_extents: Vec3::splat(0.5),
                    },
                    friction: 0.6,
                    ..Default::default()
                })
                .unwrap();
        }

        // Let the 10-box row settle (and sleep when enable_sleep=true)
        for _ in 0..120 {
            world.step(1.0 / 60.0);
        }

        // Spawn an overlapping box right between box 4 and box 5
        world
            .create_body_desc(BodyDesc {
                pose: Pose::from_position(Vec3::new(0.0, 0.5, 0.0)),
                shape: Shape::Box {
                    half_extents: Vec3::splat(0.5),
                },
                friction: 0.6,
                ..Default::default()
            })
            .unwrap();

        let mut peak_v = 0.0_f32;
        let mut settled_step: Option<usize> = None;
        for step in 1..=300 {
            world.step(1.0 / 60.0);
            let (max_pen, max_v, awake, finite) = measure_world(&world);
            assert!(finite, "non-finite state in chain compression");
            peak_v = peak_v.max(max_v);
            if settled_step.is_none() && max_pen <= PhysicsConstants::LINEAR_SLOP + 0.002 {
                settled_step = Some(step);
            }
            if matches!(step, 10 | 30 | 60 | 120 | 300) {
                println!(
                    "[Chain sleep={}] step {:3}: max_pen={:.4}m, max_v={:.3}m/s, awake={}",
                    enable_sleep, step, max_pen, max_v, awake
                );
            }
        }
        let (final_pen, _, final_awake, _) = measure_world(&world);
        println!(
            "[Chain sleep={}] SUMMARY: settled_step={:?}, final_pen={:.4}m, peak_v={:.3}m/s, final_awake={}",
            enable_sleep, settled_step, final_pen, peak_v, final_awake
        );
        assert!(peak_v < 25.0, "depenetration exploded: peak_v={peak_v}");
    }
}

#[test]
fn overlap_depenetration_five_boxes_and_mass_ratio() {
    let mut world = PhysicsWorld::new();
    let mut s = world.settings().clone();
    s.enable_sleeping = false;
    world.set_settings(s);
    world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
    add_ground(&mut world, 30.0);

    // 5 boxes heavily overlapping near the same spot
    let offsets = [
        Vec3::new(0.0, 0.5, 0.0),
        Vec3::new(0.15, 0.55, 0.05),
        Vec3::new(-0.12, 0.52, -0.08),
        Vec3::new(0.05, 0.60, -0.15),
        Vec3::new(-0.08, 0.58, 0.14),
    ];
    for pos in offsets {
        world
            .create_body_desc(BodyDesc {
                pose: Pose::from_position(pos),
                shape: Shape::Box {
                    half_extents: Vec3::splat(0.5),
                },
                friction: 0.5,
                ..Default::default()
            })
            .unwrap();
    }

    // Separate pair with 20:1 mass ratio overlapping at x=8
    let heavy = world
        .create_body_desc(BodyDesc {
            pose: Pose::from_position(Vec3::new(8.0, 0.5, 0.0)),
            shape: Shape::Box {
                half_extents: Vec3::splat(0.5),
            },
            mass: 20.0,
            friction: 0.5,
            ..Default::default()
        })
        .unwrap();
    let light = world
        .create_body_desc(BodyDesc {
            pose: Pose::from_position(Vec3::new(8.3, 0.5, 0.0)),
            shape: Shape::Box {
                half_extents: Vec3::splat(0.5),
            },
            mass: 1.0,
            friction: 0.5,
            ..Default::default()
        })
        .unwrap();

    let mut peak_v = 0.0_f32;
    for step in 1..=180 {
        world.step(1.0 / 60.0);
        let (max_pen, max_v, _, finite) = measure_world(&world);
        assert!(finite, "non-finite state in overlap depenetration");
        peak_v = peak_v.max(max_v);
        if matches!(step, 5 | 15 | 30 | 60 | 180) {
            println!(
                "[Overlap] step {:3}: max_pen={:.4}m, max_v={:.3}m/s",
                step, max_pen, max_v
            );
        }
    }
    let heavy_dx = (world.body_position(heavy).unwrap().x - 8.0).abs();
    let light_dx = (world.body_position(light).unwrap().x - 8.3).abs();
    let (final_pen, _, _, _) = measure_world(&world);
    println!(
        "[Overlap] SUMMARY: final_pen={:.4}m, peak_v={:.3}m/s, heavy_dx={:.3}m, light_dx={:.3}m",
        final_pen, peak_v, heavy_dx, light_dx
    );
    assert!(light_dx > heavy_dx * 3.0, "light body should yield far more than 20x heavy body");
    assert!(final_pen < 0.015, "overlap failed to depenetrate: final_pen={final_pen}");
}

#[test]
fn static_vise_squeeze_and_v_funnel_wedge() {
    let mut world = PhysicsWorld::new();
    let mut s = world.settings().clone();
    s.enable_sleeping = false;
    world.set_settings(s);
    world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
    add_ground(&mut world, 40.0);

    // 1. Static vise: two walls 1.90m apart, containing two 1.0m boxes (total 2.0m -> 10cm over-squeezed)
    for x in [-1.45_f32, 1.45_f32] {
        world
            .create_body_desc(BodyDesc {
                pose: Pose::from_position(Vec3::new(x, 1.5, 0.0)),
                shape: Shape::Box {
                    half_extents: Vec3::new(0.5, 1.5, 2.0),
                },
                body_type: BodyType::Static,
                friction: 0.4,
                ..Default::default()
            })
            .unwrap();
    }
    let vise_a = world
        .create_body_desc(BodyDesc {
            pose: Pose::from_position(Vec3::new(-0.45, 0.5, 0.0)),
            shape: Shape::Box {
                half_extents: Vec3::splat(0.5),
            },
            friction: 0.4,
            ..Default::default()
        })
        .unwrap();
    let vise_b = world
        .create_body_desc(BodyDesc {
            pose: Pose::from_position(Vec3::new(0.45, 0.52, 0.0)),
            shape: Shape::Box {
                half_extents: Vec3::splat(0.5),
            },
            friction: 0.4,
            ..Default::default()
        })
        .unwrap();

    // 2. V-Funnel at z=10: two 45-deg ramps forming a wedge with 15 boxes dropped inside
    world
        .create_body_desc(BodyDesc {
            pose: Pose::new(
                Vec3::new(-2.2, 2.5, 10.0),
                Quat::from_axis_angle(Vec3::Z, -FRAC_PI_4),
            ),
            shape: Shape::Box {
                half_extents: Vec3::new(3.0, 0.25, 2.5),
            },
            body_type: BodyType::Static,
            friction: 0.5,
            ..Default::default()
        })
        .unwrap();
    world
        .create_body_desc(BodyDesc {
            pose: Pose::new(
                Vec3::new(2.2, 2.5, 10.0),
                Quat::from_axis_angle(Vec3::Z, FRAC_PI_4),
            ),
            shape: Shape::Box {
                half_extents: Vec3::new(3.0, 0.25, 2.5),
            },
            body_type: BodyType::Static,
            friction: 0.5,
            ..Default::default()
        })
        .unwrap();

    for i in 0..15 {
        let row = i / 3;
        let col = i % 3;
        world
            .create_body_desc(BodyDesc {
                pose: Pose::from_position(Vec3::new(
                    (col as f32 - 1.0) * 1.05,
                    3.0 + row as f32 * 1.1,
                    10.0 + ((i % 2) as f32 - 0.5) * 0.2,
                )),
                shape: Shape::Box {
                    half_extents: Vec3::splat(0.45),
                },
                friction: 0.5,
                ..Default::default()
            })
            .unwrap();
    }

    let mut peak_v = 0.0_f32;
    for step in 1..=240 {
        world.step(1.0 / 60.0);
        let (max_pen, max_v, _, finite) = measure_world(&world);
        assert!(finite, "non-finite state in vise/funnel");
        peak_v = peak_v.max(max_v);
        if matches!(step, 30 | 60 | 120 | 240) {
            let pa = world.body_position(vise_a).unwrap();
            let pb = world.body_position(vise_b).unwrap();
            println!(
                "[Vise+Funnel] step {:3}: max_pen={:.4}m, max_v={:.3}m/s, vise_y=({:.2},{:.2})",
                step, max_pen, max_v, pa.y, pb.y
            );
        }
    }
    let pa = world.body_position(vise_a).unwrap();
    let pb = world.body_position(vise_b).unwrap();
    assert!(pa.x.abs() < 1.2 && pb.x.abs() < 1.2, "vise boxes tunneled through static walls");
    assert!(peak_v < 30.0, "vise/funnel exploded: peak_v={peak_v}");
}
