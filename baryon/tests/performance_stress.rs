use baryon::prelude::*;
use std::time::Instant;

fn run_head_on_box_benchmark(
    nx: usize,
    ny: usize,
    nz: usize,
    steps: usize,
    thread_count: usize,
) {
    let total_boxes = nx * ny * nz;
    let mut world = PhysicsWorld::new();
    world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));

    let mut settings = world.settings().clone();
    settings.thread_count = thread_count;
    world.set_settings(settings);

    world
        .create_body_desc(BodyDesc {
            pose: Pose::from_position(Vec3::new(0.0, -0.5, 0.0)),
            shape: Shape::Box {
                half_extents: Vec3::new(80.0, 0.5, 80.0),
            },
            body_type: BodyType::Static,
            friction: 0.6,
            restitution: 0.2,
            ..Default::default()
        })
        .unwrap();

    let mut handles = Vec::with_capacity(total_boxes);
    let spacing = 1.05_f32;
    let half_nx = nx / 2;
    let half_gap = 1.5_f32;
    let z_off = (nz as f32 - 1.0) * 0.5;

    let t_setup = Instant::now();
    for y in 0..ny {
        for z in 0..nz {
            for x in 0..nx {
                let is_left = x < half_nx;
                let px = if is_left {
                    -half_gap - ((half_nx - 1 - x) as f32) * spacing
                } else {
                    half_gap + ((x - half_nx) as f32) * spacing
                };
                let pz = (z as f32 - z_off) * spacing;
                let py = 0.55 + (y as f32) * spacing;
                let vx = if is_left { 10.0 } else { -10.0 };
                handles.push(
                    world
                        .create_body_desc(BodyDesc {
                            pose: Pose::from_position(Vec3::new(px, py, pz)),
                            shape: Shape::Box {
                                half_extents: Vec3::splat(0.5),
                            },
                            friction: 0.6,
                            restitution: 0.2,
                            linear_velocity: Vec3::new(vx, 0.0, 0.0),
                            ..Default::default()
                        })
                        .unwrap(),
                );
            }
        }
    }
    let setup_ms = t_setup.elapsed().as_secs_f64() * 1000.0;

    let mut sum_total_ms = 0.0_f64;
    let mut max_total_ms = 0.0_f64;
    let mut sum_bp_ms = 0.0_f64;
    let mut sum_np_ms = 0.0_f64;
    let mut sum_isl_ms = 0.0_f64;
    let mut sum_sol_ms = 0.0_f64;
    let mut sum_int_ms = 0.0_f64;

    for _ in 0..steps {
        world.step(1.0 / 60.0);
        let p = world.last_step_profile();
        sum_total_ms += p.total_ms;
        max_total_ms = max_total_ms.max(p.total_ms);
        sum_bp_ms += p.broadphase_ms;
        sum_np_ms += p.narrowphase_ms;
        sum_isl_ms += p.island_ms;
        sum_sol_ms += p.solver_ms;
        sum_int_ms += p.integrator_ms;
    }

    let last = *world.last_step_profile();
    let sleeping_count = handles
        .iter()
        .filter(|&&h| world.is_body_sleeping(h).unwrap_or(false))
        .count();
    let n = steps as f64;

    println!(
        "\n=== Baryon Head-On Perf: {total_boxes} boxes ({nx}x{ny}x{nz}, 50/50 @ +-10 m/s), threads={thread_count}, steps={steps} ==="
    );
    println!("  setup: {setup_ms:.2} ms");
    println!(
        "  avg step: {:.2} ms (max: {:.2} ms, ~{:.1} FPS)",
        sum_total_ms / n,
        max_total_ms,
        1000.0 / (sum_total_ms / n).max(1e-6)
    );
    println!(
        "  breakdown avg (ms) -> broadphase: {:.2} | narrowphase: {:.2} | island: {:.2} | solver: {:.2} | integrator: {:.2}",
        sum_bp_ms / n,
        sum_np_ms / n,
        sum_isl_ms / n,
        sum_sol_ms / n,
        sum_int_ms / n
    );
    println!(
        "  last step counts   -> bp_pairs: {} | manifolds: {} | contacts: {} | islands: {} | sleeping: {}/{}",
        last.broadphase_pair_count,
        last.manifold_count,
        last.contact_count,
        last.island_count,
        sleeping_count,
        total_boxes
    );
}

#[test]
#[ignore = "performance benchmark - run with `cargo test --release -p baryon --test performance_stress -- --ignored --nocapture`"]
fn perf_1000_boxes_collision() {
    run_head_on_box_benchmark(10, 10, 10, 120, 1);
    run_head_on_box_benchmark(10, 10, 10, 120, 4);
}

#[test]
#[ignore = "performance benchmark - run with `cargo test --release -p baryon --test performance_stress -- --ignored --nocapture`"]
fn perf_10000_boxes_collision() {
    run_head_on_box_benchmark(20, 25, 20, 60, 1);
    run_head_on_box_benchmark(20, 25, 20, 60, 4);
}
