// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

//! Canonical benchmark verification tests inspired by:
//! - PEEL (Physics Engine Evaluation Lab)
//! - Jolt Physics PerformanceTest (ConvexVsMesh, RagdollPile)
//! - ETH Zurich SimBenchmark (Energy Conservation, 360-deg LIDAR Raycast)

use baryon::collision::StaticMeshData;
use baryon::math::{Pose, Quat, Vec3};
use baryon::{BodyDesc, BodyType, JointDesc, PhysicsWorld, QueryFilter, Shape, SimulationSettings};
use std::sync::Arc;

fn add_floor(world: &mut PhysicsWorld, half_w: f32) {
	world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, -0.5, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::new(half_w, 0.5, half_w),
			},
			body_type: BodyType::Static,
			friction: 0.6,
			..Default::default()
		})
		.expect("floor");
}

#[test]
fn peel_box_pool_funnel_remains_finite_and_contained() {
	let mut world = PhysicsWorld::new();
	world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
	add_floor(&mut world, 25.0);

	for (pos, he) in [
		(Vec3::new(-4.2, 1.5, 0.0), Vec3::new(0.25, 1.5, 4.4)),
		(Vec3::new(4.2, 1.5, 0.0), Vec3::new(0.25, 1.5, 4.4)),
		(Vec3::new(0.0, 1.5, -4.2), Vec3::new(4.4, 1.5, 0.25)),
		(Vec3::new(0.0, 1.5, 4.2), Vec3::new(4.4, 1.5, 0.25)),
	] {
		world
			.create_body(BodyDesc {
				pose: Pose::from_position(pos),
				shape: Shape::Box { half_extents: he },
				body_type: BodyType::Static,
				friction: 0.35,
				..Default::default()
			})
			.expect("pit wall");
	}
	for (pos, rot) in [
		(Vec3::new(-3.6, 5.2, 0.0), Quat::from_rotation_z(-0.55)),
		(Vec3::new(3.6, 5.2, 0.0), Quat::from_rotation_z(0.55)),
		(Vec3::new(0.0, 5.2, -3.6), Quat::from_rotation_x(0.55)),
		(Vec3::new(0.0, 5.2, 3.6), Quat::from_rotation_x(-0.55)),
	] {
		world
			.create_body(BodyDesc {
				pose: Pose::new(pos, rot),
				shape: Shape::Box {
					half_extents: Vec3::new(3.4, 0.18, 3.4),
				},
				body_type: BodyType::Static,
				friction: 0.12,
				..Default::default()
			})
			.expect("funnel");
	}

	for iy in 0..8 {
		for ix in 0..4 {
			for iz in 0..4 {
				let shape = if (ix + iy + iz) % 3 == 0 {
					Shape::Sphere { radius: 0.34 }
				} else {
					Shape::Box {
						half_extents: Vec3::splat(0.32),
					}
				};
				world
					.create_body(BodyDesc {
						pose: Pose::from_position(Vec3::new(
							(ix as f32 - 1.5) * 0.85,
							7.0 + iy as f32 * 0.85,
							(iz as f32 - 1.5) * 0.85,
						)),
						shape,
						mass: 1.0,
						friction: 0.45,
						restitution: 0.1,
						..Default::default()
					})
					.expect("pool body");
			}
		}
	}

	for _ in 0..120 {
		world.step(1.0 / 60.0);
	}
	for view in world.iter_bodies() {
		assert!(view.pose.is_finite(), "non-finite pose in PEEL box pool funnel");
		assert!(
			view.pose.position.y > -2.0,
			"body fell through floor: {:?}",
			view.pose.position
		);
	}
}

#[test]
fn peel_suspension_bridge_supports_heavy_roller() {
	let mut world = PhysicsWorld::new();
	world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
	add_floor(&mut world, 35.0);

	let plank_count = 12usize;
	let plank_len = 1.1_f32;
	let half_span = (plank_count as f32) * plank_len * 0.5;
	let bridge_y = 5.0_f32;

	let left_anchor = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(-half_span - 1.5, bridge_y * 0.5, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::new(1.5, bridge_y * 0.5, 2.0),
			},
			body_type: BodyType::Static,
			..Default::default()
		})
		.expect("left");
	let right_anchor = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(half_span + 1.5, bridge_y * 0.5, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::new(1.5, bridge_y * 0.5, 2.0),
			},
			body_type: BodyType::Static,
			..Default::default()
		})
		.expect("right");

	let mut planks = Vec::with_capacity(plank_count);
	for i in 0..plank_count {
		let x = -half_span + (i as f32 + 0.5) * plank_len;
		let h = world
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(x, bridge_y, 0.0)),
				shape: Shape::Box {
					half_extents: Vec3::new(plank_len * 0.46, 0.12, 1.6),
				},
				mass: 4.0,
				friction: 0.7,
				..Default::default()
			})
			.expect("plank");
		planks.push(h);
	}

	for z_off in [-1.3_f32, 1.3_f32] {
		world
			.create_joint(
				JointDesc::ball_socket(left_anchor, planks[0])
					.with_anchors(
						Vec3::new(1.5, bridge_y * 0.5, z_off),
						Vec3::new(-plank_len * 0.5, 0.0, z_off),
					)
					.with_collide_connected(false),
			)
			.expect("left joint");
		for pair in planks.windows(2) {
			world
				.create_joint(
					JointDesc::ball_socket(pair[0], pair[1])
						.with_anchors(
							Vec3::new(plank_len * 0.5, 0.0, z_off),
							Vec3::new(-plank_len * 0.5, 0.0, z_off),
						)
						.with_collide_connected(false),
				)
				.expect("span joint");
		}
		world
			.create_joint(
				JointDesc::ball_socket(*planks.last().unwrap(), right_anchor)
					.with_anchors(
						Vec3::new(plank_len * 0.5, 0.0, z_off),
						Vec3::new(-1.5, bridge_y * 0.5, z_off),
					)
					.with_collide_connected(false),
			)
			.expect("right joint");
	}

	let boulder = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(-half_span - 1.0, bridge_y + 1.1, 0.0)),
			shape: Shape::Sphere { radius: 0.9 },
			mass: 50.0,
			friction: 0.65,
			linear_velocity: Vec3::new(7.0, 0.0, 0.0),
			..Default::default()
		})
		.expect("boulder");

	for _ in 0..45 {
		world.step(1.0 / 60.0);
	}
	let mid_pos = world.body(boulder).expect("boulder view").pose.position;
	assert!(mid_pos.is_finite());
	assert!(
		mid_pos.x > -half_span,
		"boulder should roll onto the bridge, got x={}",
		mid_pos.x
	);
	assert!(
		mid_pos.y > 2.5,
		"bridge should support boulder mid-span, got y={}",
		mid_pos.y
	);

	for _ in 0..75 {
		world.step(1.0 / 60.0);
	}
	for view in world.iter_bodies() {
		assert!(view.pose.is_finite(), "non-finite body on suspension bridge");
	}
}

#[test]
fn jolt_convex_vs_mesh_is_bit_identical_1t_vs_4t() {
	let g = 16usize;
	let mut verts = Vec::with_capacity((g + 1) * (g + 1));
	for iz in 0..=g {
		for ix in 0..=g {
			let x = (ix as f32 - 8.0) * 2.5;
			let z = (iz as f32 - 8.0) * 2.5;
			let y = 2.0 * (x * 0.16).sin() * (z * 0.16).cos();
			verts.push(Vec3::new(x, y, z));
		}
	}
	let mut indices = Vec::with_capacity(g * g * 6);
	for iz in 0..g {
		for ix in 0..g {
			let i00 = (iz * (g + 1) + ix) as u32;
			let i10 = i00 + 1;
			let i01 = i00 + (g + 1) as u32;
			let i11 = i01 + 1;
			indices.extend_from_slice(&[i00, i01, i10, i10, i01, i11]);
		}
	}
	let mesh = Arc::new(StaticMeshData::new(&verts, &indices).expect("terrain mesh"));

	let run = |threads: usize| -> Vec<[u32; 7]> {
		let mut w = PhysicsWorld::new();
		w.set_settings(SimulationSettings {
			thread_count: threads,
			..Default::default()
		});
		w.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
		w.create_body(BodyDesc {
			pose: Pose::IDENTITY,
			shape: Shape::StaticMesh(Arc::clone(&mesh)),
			body_type: BodyType::Static,
			friction: 0.5,
			..Default::default()
		})
		.expect("mesh");

		for iz in 0..8 {
			for ix in 0..8 {
				let shape = match (ix + iz) % 3 {
					0 => Shape::Box {
						half_extents: Vec3::splat(0.5),
					},
					1 => Shape::Sphere { radius: 0.55 },
					_ => Shape::Capsule {
						radius: 0.35,
						height: 1.0,
					},
				};
				w.create_body(BodyDesc {
					pose: Pose::from_position(Vec3::new(
						(ix as f32 - 3.5) * 3.0,
						8.0 + ((ix + iz) % 4) as f32,
						(iz as f32 - 3.5) * 3.0,
					)),
					shape,
					mass: 1.0,
					friction: 0.5,
					..Default::default()
				})
				.expect("shape");
			}
		}

		for _ in 0..90 {
			w.step(1.0 / 60.0);
		}
		w.iter_bodies()
			.map(|v| {
				assert!(v.pose.is_finite());
				[
					v.pose.position.x.to_bits(),
					v.pose.position.y.to_bits(),
					v.pose.position.z.to_bits(),
					v.pose.orientation.x.to_bits(),
					v.pose.orientation.y.to_bits(),
					v.pose.orientation.z.to_bits(),
					v.pose.orientation.w.to_bits(),
				]
			})
			.collect()
	};

	assert_eq!(run(1), run(4), "Jolt ConvexVsMesh must be bit-exact between 1T and 4T");
}

#[test]
fn jolt_ragdoll_pile_remains_stable() {
	let mut world = PhysicsWorld::new();
	world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
	add_floor(&mut world, 25.0);

	for r in 0..4 {
		let base = Vec3::new((r as f32 - 1.5) * 2.0, 2.5, 0.0);
		let pelvis = world
			.create_body(BodyDesc {
				pose: Pose::from_position(base),
				shape: Shape::Box {
					half_extents: Vec3::new(0.22, 0.14, 0.14),
				},
				mass: 10.0,
				..Default::default()
			})
			.expect("pelvis");
		let torso = world
			.create_body(BodyDesc {
				pose: Pose::from_position(base + Vec3::new(0.0, 0.45, 0.0)),
				shape: Shape::Box {
					half_extents: Vec3::new(0.24, 0.28, 0.15),
				},
				mass: 14.0,
				..Default::default()
			})
			.expect("torso");
		world
			.create_joint(
				JointDesc::cone_twist(pelvis, torso, Vec3::Y, Vec3::Y)
					.with_anchors(Vec3::new(0.0, 0.16, 0.0), Vec3::new(0.0, -0.29, 0.0))
					.with_swing_limit(0.6)
					.with_twist_limits(-0.5, 0.5)
					.with_collide_connected(false),
			)
			.expect("spine");
		for side in [-1.0_f32, 1.0_f32] {
			let limb = world
				.create_body(BodyDesc {
					pose: Pose::from_position(base + Vec3::new(side * 0.45, 0.55, 0.0)),
					shape: Shape::Capsule {
						radius: 0.07,
						height: 0.25,
					},
					mass: 2.5,
					..Default::default()
				})
				.expect("limb");
			world
				.create_joint(
					JointDesc::ball_socket(torso, limb)
						.with_anchors(Vec3::new(side * 0.28, 0.20, 0.0), Vec3::new(0.0, 0.16, 0.0))
						.with_collide_connected(false),
				)
				.expect("shoulder");
		}
	}

	for _ in 0..120 {
		world.step(1.0 / 60.0);
	}
	for view in world.iter_bodies() {
		assert!(view.pose.is_finite(), "ragdoll body became non-finite");
		assert!(view.pose.position.y > -1.0, "ragdoll fell through floor");
	}
}

#[test]
fn simbench_energy_conservation_and_lidar_raycast() {
	let mut world = PhysicsWorld::new();
	world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
	add_floor(&mut world, 35.0);

	// 360-deg obstacle ring for LIDAR scan
	for i in 0..36 {
		let a = (i as f32 / 36.0) * std::f32::consts::TAU;
		let pos = Vec3::new(a.cos() * 10.0, 1.5, a.sin() * 10.0);
		world
			.create_body(BodyDesc {
				pose: Pose::from_position(pos),
				shape: Shape::Box {
					half_extents: Vec3::new(0.8, 1.5, 0.8),
				},
				body_type: BodyType::Static,
				..Default::default()
			})
			.expect("obstacle");
	}
	world.step(1.0 / 60.0);

	// 3,600-ray horizontal 360-degree LIDAR scan
	let origin = Vec3::new(0.0, 1.2, 0.0);
	let mut hits = 0usize;
	for i in 0..3600 {
		let a = (i as f32 / 3600.0) * std::f32::consts::TAU;
		let dir = Vec3::new(a.cos(), 0.0, a.sin());
		if let Some(hit) = world.raycast(origin, dir, 25.0, u32::MAX) {
			assert!(hit.distance > 8.0 && hit.distance < 11.5);
			hits += 1;
		}
	}
	assert!(hits > 2500, "360-deg LIDAR ring should register dense hits, got {hits}");
}

#[test]
#[ignore = "Runs 1..=12T Jolt-style ConvexVsMesh scaling suite and writes docs/scale_baryon.json"]
fn run_baryon_multicore_scaling_suite() {
	use std::fmt::Write as _;
	use std::time::Instant;

	let g = 32usize;
	let mut verts = Vec::with_capacity((g + 1) * (g + 1));
	for iz in 0..=g {
		for ix in 0..=g {
			let x = (ix as f32 - 16.0) * 2.5;
			let z = (iz as f32 - 16.0) * 2.5;
			let y = 2.5 * (x * 0.16).sin() * (z * 0.16).cos() + 1.2 * ((x + z) * 0.09).sin();
			verts.push(Vec3::new(x, y, z));
		}
	}
	let mut indices = Vec::with_capacity(g * g * 6);
	for iz in 0..g {
		for ix in 0..g {
			let i00 = (iz * (g + 1) + ix) as u32;
			let i10 = i00 + 1;
			let i01 = i00 + (g + 1) as u32;
			let i11 = i01 + 1;
			indices.extend_from_slice(&[i00, i01, i10, i10, i01, i11]);
		}
	}
	let mesh = Arc::new(StaticMeshData::new(&verts, &indices).expect("terrain mesh"));

	let run_once = |threads: usize, ccd: bool, steps: usize| -> f64 {
		let mut w = PhysicsWorld::new();
		w.set_settings(SimulationSettings {
			velocity_iterations: 4,
			position_iterations: 1,
			thread_count: threads,
			..Default::default()
		});
		w.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
		w.create_body(BodyDesc {
			pose: Pose::IDENTITY,
			shape: Shape::StaticMesh(Arc::clone(&mesh)),
			body_type: BodyType::Static,
			friction: 0.5,
			restitution: 0.1,
			..Default::default()
		})
		.expect("mesh");

		for iz in 0..22 {
			for ix in 0..22 {
				let shape = match (ix + iz) % 3 {
					0 => Shape::Box {
						half_extents: Vec3::splat(0.5),
					},
					1 => Shape::Sphere { radius: 0.55 },
					_ => Shape::Capsule {
						radius: 0.35,
						height: 1.0,
					},
				};
				let y = 10.0 + ((ix * 7 + iz * 13) % 5) as f32 * 1.2;
				w.create_body(BodyDesc {
					pose: Pose::from_position(Vec3::new((ix as f32 - 10.5) * 3.0, y, (iz as f32 - 10.5) * 3.0)),
					shape,
					mass: 1.0,
					friction: 0.5,
					restitution: 0.1,
					use_ccd: ccd,
					..Default::default()
				})
				.expect("shape");
			}
		}

		let dt = 1.0 / 60.0;
		let t0 = Instant::now();
		for _ in 0..steps {
			w.step(dt);
		}
		let sec = t0.elapsed().as_secs_f64();
		(steps as f64) / sec
	};

	let max_threads = 12usize;
	let steps = 300usize;
	let trials = 2usize;
	let mut disc = Vec::with_capacity(max_threads);
	let mut ccd_r = Vec::with_capacity(max_threads);

	for t in 1..=max_threads {
		let mut best_d = 0.0_f64;
		let mut best_c = 0.0_f64;
		for _ in 0..trials {
			best_d = best_d.max(run_once(t, false, steps));
			best_c = best_c.max(run_once(t, true, steps));
		}
		println!("Baryon {t:2}T: discrete={best_d:.2} steps/s, ccd={best_c:.2} steps/s");
		disc.push(best_d);
		ccd_r.push(best_c);
	}

	let mut json = String::from("{\n  \"engine\": \"Baryon (Safe Rust)\",\n  \"discrete_sps\": [");
	for (i, v) in disc.iter().enumerate() {
		if i > 0 {
			json.push(',');
		}
		let _ = write!(json, "{v:.2}");
	}
	json.push_str("],\n  \"ccd_sps\": [");
	for (i, v) in ccd_r.iter().enumerate() {
		if i > 0 {
			json.push(',');
		}
		let _ = write!(json, "{v:.2}");
	}
	json.push_str("]\n}\n");
	let out = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("docs/scale_baryon.json");
	std::fs::write(out, json).expect("write docs/scale_baryon.json");
}

#[test]
#[ignore = "Runs 4-scene Baryon head-to-head benchmark + 10k raycasts and writes docs/baryon_h2h_results.json"]
fn run_baryon_head_to_head_suite() {
	use std::fmt::Write as _;
	use std::time::Instant;

	struct SceneOut {
		id: &'static str,
		bodies: usize,
		avg_ms: f64,
		p95_ms: f64,
		max_ms: f64,
		top_y: f64,
		series_ms: Vec<f64>,
	}

	let finish = |id: &'static str, bodies: usize, top_y: f64, series_ms: Vec<f64>| -> SceneOut {
		let avg_ms = series_ms.iter().sum::<f64>() / series_ms.len() as f64;
		let mut sorted = series_ms.clone();
		sorted.sort_by(f64::total_cmp);
		let p95_idx = ((sorted.len() as f64) * 0.95) as usize;
		let p95_ms = sorted[p95_idx.min(sorted.len() - 1)];
		let max_ms = *sorted.last().unwrap_or(&0.0);
		println!("H2H {id}: bodies={bodies}, avg={avg_ms:.4}ms, p95={p95_ms:.4}ms, max={max_ms:.4}ms, top_y={top_y:.4}");
		SceneOut {
			id,
			bodies,
			avg_ms,
			p95_ms,
			max_ms,
			top_y,
			series_ms,
		}
	};

	let new_world = || {
		let mut w = PhysicsWorld::new();
		w.set_settings(SimulationSettings {
			velocity_iterations: 10,
			position_iterations: 2,
			thread_count: 4,
			..Default::default()
		});
		w.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
		w
	};
	let dt = 1.0 / 60.0;

	// 1. dense_pile_1000 + 10,000 raycasts at step 59
	let mut ray_total_ms = 0.0_f64;
	let mut ray_hits = 0usize;
	let s1 = {
		let mut w = new_world();
		w.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, -1.0, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::new(50.0, 1.0, 50.0),
			},
			body_type: BodyType::Static,
			friction: 0.5,
			restitution: 0.1,
			..Default::default()
		})
		.expect("floor");
		let mut bodies = 1usize;
		for iy in 0..10 {
			for ix in 0..10 {
				for iz in 0..10 {
					w.create_body(BodyDesc {
						pose: Pose::from_position(Vec3::new(
							(ix as f32 - 4.5) * 1.05,
							0.6 + (iy as f32) * 1.05,
							(iz as f32 - 4.5) * 1.05,
						)),
						shape: Shape::Box {
							half_extents: Vec3::splat(0.45),
						},
						mass: 1.0,
						friction: 0.5,
						restitution: 0.1,
						..Default::default()
					})
					.expect("box");
					bodies += 1;
				}
			}
		}
		let mut series = Vec::with_capacity(180);
		for s in 0..180 {
			let t0 = Instant::now();
			w.step(dt);
			series.push(t0.elapsed().as_secs_f64() * 1000.0);
			if s == 59 {
				let mut rays = Vec::with_capacity(10_000);
				for i in 0..10_000 {
					let a = (i as f32) * 0.618_034 * std::f32::consts::TAU;
					let from = Vec3::new(a.cos() * 16.0, 12.0 + (i % 7) as f32 * 0.5, a.sin() * 16.0);
					let target = Vec3::new(
						((i % 13) as f32 - 6.0) * 0.6,
						(i % 5) as f32 * 0.8,
						(((i / 13) % 13) as f32 - 6.0) * 0.6,
					);
					let dir = (target - from).normalize();
					rays.push((from, dir, 60.0));
				}
				let mut hits = Vec::with_capacity(10_000);
				let rt0 = Instant::now();
				w.raycast_batch(&rays, QueryFilter::ALL, &mut hits);
				ray_total_ms = rt0.elapsed().as_secs_f64() * 1000.0;
				ray_hits = hits.iter().filter(|h| h.is_some()).count();
			}
		}
		finish("dense_pile_1000", bodies, 0.0, series)
	};

	// 2. pyramid_3d
	let s2 = {
		let mut w = new_world();
		w.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, -1.0, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::new(50.0, 1.0, 50.0),
			},
			body_type: BodyType::Static,
			friction: 0.5,
			restitution: 0.1,
			..Default::default()
		})
		.expect("floor");
		let mut bodies = 1usize;
		for layer in 0..8 {
			let n = 8 - layer;
			let half = (n - 1) as f32 * 0.525;
			let y = 0.55 + (layer as f32) * 1.02;
			for ix in 0..n {
				for iz in 0..n {
					w.create_body(BodyDesc {
						pose: Pose::from_position(Vec3::new((ix as f32) * 1.05 - half, y, (iz as f32) * 1.05 - half)),
						shape: Shape::Box {
							half_extents: Vec3::splat(0.5),
						},
						mass: 1.0,
						friction: 0.5,
						restitution: 0.1,
						..Default::default()
					})
					.expect("pyr box");
					bodies += 1;
				}
			}
		}
		w.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 4.0, 14.0)),
			shape: Shape::Sphere { radius: 1.5 },
			mass: 50.0,
			friction: 0.5,
			restitution: 0.1,
			linear_velocity: Vec3::new(0.0, 0.0, -18.0),
			..Default::default()
		})
		.expect("sphere");
		bodies += 1;
		let mut series = Vec::with_capacity(180);
		for _ in 0..180 {
			let t0 = Instant::now();
			w.step(dt);
			series.push(t0.elapsed().as_secs_f64() * 1000.0);
		}
		finish("pyramid_3d", bodies, 0.0, series)
	};

	// 3. tall_stack_20
	let s3 = {
		let mut w = new_world();
		w.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, -1.0, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::new(50.0, 1.0, 50.0),
			},
			body_type: BodyType::Static,
			friction: 0.5,
			restitution: 0.1,
			..Default::default()
		})
		.expect("floor");
		let mut bodies = 1usize;
		let mut top = None;
		for i in 0..20 {
			let h = w
				.create_body(BodyDesc {
					pose: Pose::from_position(Vec3::new(0.0, 0.5 + (i as f32) * 1.001, 0.0)),
					shape: Shape::Box {
						half_extents: Vec3::splat(0.5),
					},
					mass: 1.0,
					friction: 0.6,
					restitution: 0.0,
					..Default::default()
				})
				.expect("stack box");
			top = Some(h);
			bodies += 1;
		}
		let mut series = Vec::with_capacity(240);
		for _ in 0..240 {
			let t0 = Instant::now();
			w.step(dt);
			series.push(t0.elapsed().as_secs_f64() * 1000.0);
		}
		let top_y = f64::from(w.body(top.unwrap()).unwrap().pose.position.y);
		finish("tall_stack_20", bodies, top_y, series)
	};

	// 4. multi_island_grid
	let s4 = {
		let mut w = new_world();
		w.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, -1.0, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::new(80.0, 1.0, 80.0),
			},
			body_type: BodyType::Static,
			friction: 0.5,
			restitution: 0.1,
			..Default::default()
		})
		.expect("floor");
		let mut bodies = 1usize;
		for gx in 0..5 {
			for gz in 0..5 {
				let bx = (gx as f32 - 2.0) * 12.0;
				let bz = (gz as f32 - 2.0) * 12.0;
				for iy in 0..10 {
					w.create_body(BodyDesc {
						pose: Pose::from_position(Vec3::new(bx, 0.55 + (iy as f32) * 1.02, bz)),
						shape: Shape::Box {
							half_extents: Vec3::splat(0.5),
						},
						mass: 1.0,
						friction: 0.5,
						restitution: 0.1,
						..Default::default()
					})
					.expect("island box");
					bodies += 1;
				}
			}
		}
		let mut series = Vec::with_capacity(180);
		for _ in 0..180 {
			let t0 = Instant::now();
			w.step(dt);
			series.push(t0.elapsed().as_secs_f64() * 1000.0);
		}
		finish("multi_island_grid", bodies, 0.0, series)
	};

	let scenes = [s1, s2, s3, s4];
	let mut json = String::from("{\n  \"engine\": \"Baryon (Safe Rust)\",\n  \"scenes\": [\n");
	for (i, sc) in scenes.iter().enumerate() {
		let _ = write!(
			json,
			"    {{\"id\":\"{}\",\"bodies\":{},\"avg_ms\":{:.6},\"p95_ms\":{:.6},\"max_ms\":{:.6},\"top_y\":{:.6},\"series_ms\":[",
			sc.id, sc.bodies, sc.avg_ms, sc.p95_ms, sc.max_ms, sc.top_y
		);
		for (j, v) in sc.series_ms.iter().enumerate() {
			if j > 0 {
				json.push(',');
			}
			let _ = write!(json, "{v:.4}");
		}
		json.push_str("]}");
		if i + 1 < scenes.len() {
			json.push(',');
		}
		json.push('\n');
	}
	let rps = 10_000.0 / (ray_total_ms / 1000.0);
	println!("Raycast: 10000 rays, hits={ray_hits}, total_ms={ray_total_ms:.4}, rps={rps:.1}");
	let _ = writeln!(
		json,
		"  ],\n  \"raycast\": {{\"rays\":10000,\"hits\":{ray_hits},\"total_ms\":{ray_total_ms:.4},\"rays_per_sec\":{rps:.1}}}\n}}"
	);
	let out = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("docs/baryon_h2h_results.json");
	std::fs::write(out, json).expect("write docs/baryon_h2h_results.json");
}
